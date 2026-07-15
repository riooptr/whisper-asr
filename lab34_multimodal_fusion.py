"""
Lab 3.4 – Simple Multimodal Fusion: Image + Metadata
PADL Module 3 – Multimodal Learning, Signal Processing, and Audio

Jalankan: python lab34_multimodal_fusion.py
Dataset CIFAR-10 akan otomatis didownload (~170MB).
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import time

torch.manual_seed(42)
np.random.seed(42)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS     = 10
BATCH_SIZE = 128
LR         = 1e-3

CIFAR_CLASSES = ['airplane','automobile','bird','cat','deer',
                 'dog','frog','horse','ship','truck']
print(f"Device: {DEVICE}")

# ========================================================
# 1. Dataset: CIFAR-10 + Synthetic Metadata
# ========================================================
class CIFAR10WithMeta(Dataset):
    """
    CIFAR-10 augmented with two metadata features:
    (1) synthetic_sensor: class-correlated noise (simulates a sensor reading)
    (2) real_brightness : actual mean pixel brightness of the image
    """
    def __init__(self, root, train=True, transform=None, meta_mode="synthetic"):
        self.base       = datasets.CIFAR10(root=root, train=train,
                                           download=True, transform=transform)
        self.meta_mode  = meta_mode
        np.random.seed(0 if train else 1)
        n = len(self.base)
        # Synthetic: class_idx/9 + noise
        self.synthetic_meta = np.array([
            self.base.targets[i] / 9.0 + np.random.randn() * 0.15
            for i in range(n)
        ], dtype=np.float32)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        if self.meta_mode == "synthetic":
            meta = torch.tensor([self.synthetic_meta[idx]])  # (1,)
        else:  # "brightness"
            # Actual brightness: mean of all pixels across channels
            meta = torch.tensor([img.mean().item()])          # (1,)
        return img, meta, label

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])
transform_val = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# ========================================================
# 2. Models
# ========================================================
class ImageOnlyModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, img, meta=None):
        return self.head(self.cnn(img))

class MultimodalModel(nn.Module):
    """Late fusion: image encoder + metadata MLP, then concatenate."""
    def __init__(self, meta_dim=1, num_classes=10):
        super().__init__()
        self.img_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )  # output: (B, 128)
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 32), nn.ReLU(),
            nn.Linear(32, 32)
        )  # output: (B, 32)
        self.fusion_head = nn.Sequential(
            nn.Linear(128 + 32, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, img, meta):
        img_feat  = self.img_encoder(img)
        meta_feat = self.meta_encoder(meta)
        fused     = torch.cat([img_feat, meta_feat], dim=1)
        return self.fusion_head(fused)

# ========================================================
# 3. Training
# ========================================================
def run_experiment(model, train_loader, val_loader, name, epochs=EPOCHS):
    opt       = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.to(DEVICE)
    history = {"train_acc": [], "val_acc": [], "per_class_correct": None}
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for img, meta, label in train_loader:
            img, meta, label = img.to(DEVICE), meta.to(DEVICE), label.to(DEVICE)
            opt.zero_grad()
            out  = model(img, meta)
            loss = criterion(out, label)
            loss.backward()
            opt.step()
            correct += (out.argmax(1) == label).sum().item()
            total   += label.size(0)
        scheduler.step()
        train_acc = correct / total

        # Validation
        model.eval()
        v_correct, v_total = 0, 0
        class_correct = [0] * 10
        class_total   = [0] * 10
        with torch.no_grad():
            for img, meta, label in val_loader:
                img, meta, label = img.to(DEVICE), meta.to(DEVICE), label.to(DEVICE)
                preds = model(img, meta).argmax(1)
                v_correct += (preds == label).sum().item()
                v_total   += label.size(0)
                for c in range(10):
                    mask = (label == c)
                    class_correct[c] += (preds[mask] == label[mask]).sum().item()
                    class_total[c]   += mask.sum().item()
        val_acc = v_correct / v_total
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if epoch == epochs:
            history["per_class_correct"] = [
                class_correct[c] / max(class_total[c], 1) for c in range(10)
            ]
        if epoch % 5 == 0:
            print(f"  [{name}] Epoch {epoch:3d} | Train: {train_acc:.3f} | Val: {val_acc:.3f}")
    elapsed = time.time() - start
    print(f"  [{name}] Done in {elapsed:.1f}s | Final Val: {val_acc:.4f}")
    return val_acc, history

# ========================================================
# 4. Run both experiments: synthetic metadata & brightness
# ========================================================
results = {}

for meta_mode in ["synthetic", "brightness"]:
    print(f"\n{'='*55}")
    print(f"Meta mode: {meta_mode.upper()}")
    print('='*55)
    train_ds = CIFAR10WithMeta("./data", train=True,  transform=transform,     meta_mode=meta_mode)
    val_ds   = CIFAR10WithMeta("./data", train=False, transform=transform_val, meta_mode=meta_mode)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    img_only_model    = ImageOnlyModel()
    multimodal_model  = MultimodalModel()

    print("\n--- Training Image-Only ---")
    img_acc, img_hist = run_experiment(img_only_model, train_loader, val_loader,
                                       name=f"Image-Only [{meta_mode}]")
    print("\n--- Training Multimodal ---")
    mm_acc, mm_hist   = run_experiment(multimodal_model, train_loader, val_loader,
                                       name=f"Multimodal [{meta_mode}]")

    improvement = (mm_acc - img_acc) * 100
    print(f"\n[{meta_mode}] Image-Only: {img_acc:.4f} | Multimodal: {mm_acc:.4f} | Δ: {improvement:+.2f}%")
    results[meta_mode] = {
        "img_acc": img_acc, "mm_acc": mm_acc,
        "improvement": improvement,
        "img_hist": img_hist, "mm_hist": mm_hist
    }

# ========================================================
# 5. Plots
# ========================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for i, (meta_mode, res) in enumerate(results.items()):
    ax = axes[i]
    ep = range(1, EPOCHS + 1)
    ax.plot(ep, res["img_hist"]["val_acc"], "b-",  label="Image-Only",  linewidth=2)
    ax.plot(ep, res["mm_hist"]["val_acc"],  "r--", label="Multimodal",  linewidth=2)
    ax.fill_between(ep, res["img_hist"]["val_acc"], res["mm_hist"]["val_acc"],
                    alpha=0.15, color="green", label="Δ gap")
    ax.set_title(f"Validation Accuracy — {meta_mode.capitalize()} Metadata")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(True, alpha=0.4)
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("lab34_accuracy_curves.png", dpi=150)
plt.show()
print("Saved: lab34_accuracy_curves.png")

# Per-class accuracy comparison (synthetic only)
res_syn = results["synthetic"]
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(10); w = 0.35
ax.bar(x - w/2, res_syn["img_hist"]["per_class_correct"], w,
       label="Image-Only", color="#3498db", alpha=0.85)
ax.bar(x + w/2, res_syn["mm_hist"]["per_class_correct"],  w,
       label="Multimodal", color="#e74c3c", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(CIFAR_CLASSES, rotation=30)
ax.set_ylabel("Per-Class Accuracy"); ax.set_ylim(0, 1)
ax.set_title("Per-Class Accuracy: Image-Only vs Multimodal (Synthetic Meta)")
ax.legend(); ax.grid(True, axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("lab34_per_class_accuracy.png", dpi=150)
plt.show()
print("Saved: lab34_per_class_accuracy.png")

# Summary bar
fig, ax = plt.subplots(figsize=(7, 4))
labels = [f"Image-Only\n(synthetic)", f"Multimodal\n(synthetic)",
          f"Image-Only\n(brightness)", f"Multimodal\n(brightness)"]
values = [results["synthetic"]["img_acc"], results["synthetic"]["mm_acc"],
          results["brightness"]["img_acc"], results["brightness"]["mm_acc"]]
colors_bar = ["#3498db", "#e74c3c", "#2980b9", "#c0392b"]
bars = ax.bar(labels, values, color=colors_bar, edgecolor="black", linewidth=0.7)
ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=4, fontsize=9)
ax.set_ylim(0, 1); ax.set_ylabel("Validation Accuracy")
ax.set_title("Summary: Image-Only vs Multimodal Fusion")
ax.grid(True, axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("lab34_summary.png", dpi=150)
plt.show()
print("Saved: lab34_summary.png")
print("\nLab 3.4 complete!")
