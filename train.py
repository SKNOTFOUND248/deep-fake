# train_colab.py
import os
import torch
import timm
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score


class FacesDataset(Dataset):
    def __init__(self, folder, label, transform=None):
        self.paths = list(Path(folder).rglob("*.jpg"))
        self.transform = transform
        self.label = label  # 1 for real, 0 for fake
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.label, dtype=torch.float32)

train_real_dir = "dataset/real_vs_fake/real-vs-fake/train/real"
train_fake_dir = "dataset/real_vs_fake/real-vs-fake/train/fake"
val_real_dir = "dataset/real_vs_fake/real-vs-fake/valid/real"
val_fake_dir = "dataset/real_vs_fake/real-vs-fake/valid/fake"

tf_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

tf_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


real_ds = FacesDataset(train_real_dir, label=1, transform=tf_train)
fake_ds = FacesDataset(train_fake_dir, label=0, transform=tf_train)
train_ds = ConcatDataset([real_ds, fake_ds])

val_real_ds = FacesDataset(val_real_dir, label=1, transform=tf_val)
val_fake_ds = FacesDataset(val_fake_dir, label=0, transform=tf_val)
val_ds = ConcatDataset([val_real_ds, val_fake_ds])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model("tf_efficientnet_b0", pretrained=True, num_classes=1).to(device)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)


def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, preds, labs = 0, [], []
    for imgs, labels in tqdm(loader, desc="Train" if train else "Val"):
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        with torch.set_grad_enabled(train):
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds.extend(outputs.detach().cpu().sigmoid().numpy().flatten())
        labs.extend(labels.cpu().numpy().flatten())
    # Safe AUC (avoid NaN)
    try:
        auc = roc_auc_score(labs, preds)
    except ValueError:
        auc = 0.0
    return total_loss / len(loader.dataset), auc


best_auc = 0
epochs = 5

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    tr_loss, tr_auc = run_epoch(train_loader, train=True)
    val_loss, val_auc = run_epoch(val_loader, train=False)
    print(f"Train Loss={tr_loss:.4f}, AUC={tr_auc:.4f} | Val Loss={val_loss:.4f}, AUC={val_auc:.4f}")

    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Saved checkpoint (best AUC={best_auc:.4f})")

print("Training complete.")
