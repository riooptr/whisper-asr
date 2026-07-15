"""
Lab 3.1 – Audio Classification: CNN vs. Transformer
PADL Module 3 – Multimodal Learning, Signal Processing, and Audio

Jalankan dengan: python lab31_audio_classification.py
Dataset akan otomatis didownload dari SpeechCommands (torchaudio)
"""

import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Subset
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---- Hyperparameters ----
SAMPLE_RATE = 16000
N_MELS     = 80
N_FFT      = 400
HOP_LENGTH = 160      # 10 ms hop at 16 kHz
MAX_LEN    = 101      # ~1 second of frames
BATCH_SIZE = 32
EPOCHS     = 5
LR         = 1e-3
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES    = ['yes','no','up','down','left','right','on','off','stop','go']

print(f"Device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")

# ---- Mel-spectrogram transform ----
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)
to_db = T.AmplitudeToDB()

def preprocess(waveform, sr):
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    target_len = SAMPLE_RATE
    if waveform.shape[-1] < target_len:
        waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.shape[-1]))
    else:
        waveform = waveform[..., :target_len]
    mel = to_db(mel_transform(waveform))
    return mel  # (1, 80, 101)

# ---- Dataset loader ----
class SpeechCommandsSubset(torch.utils.data.Dataset):
    def __init__(self, root="./data", subset="training"):
        print(f"  Downloading/loading SpeechCommands ({subset})...")
        self.dataset = torchaudio.datasets.SPEECHCOMMANDS(
            root=root, download=True, subset=subset
        )
        self.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        # Filter only the 10 target classes
        self.indices = [
            i for i in range(len(self.dataset))
            if self.dataset[i][2] in self.class_to_idx
        ]
        print(f"  Found {len(self.indices)} samples for {subset}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        waveform, sr, label, *_ = self.dataset[real_idx]
        mel = preprocess(waveform, sr)
        return mel, self.class_to_idx[label]

# ---- Model A: Small 2D-CNN ----
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x).squeeze(-1).squeeze(-1)
        return self.classifier(x)

# ---- Model B: Tiny Transformer Encoder ----
class TinyAudioTransformer(nn.Module):
    def __init__(self, n_mels=80, d_model=128, nhead=4,
                 num_layers=2, num_classes=10, max_len=101):
        super().__init__()
        self.input_proj = nn.Linear(n_mels, d_model)
        self.pos_emb    = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.transformer  = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier   = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)   # (B, T, N_MELS)
        B, T, _ = x.shape
        x   = self.input_proj(x)
        pos = torch.arange(T, device=x.device)
        x   = x + self.pos_emb(pos).unsqueeze(0)
        x   = self.transformer(x)
        x   = x.mean(dim=1)
        return self.classifier(x)

# ---- Training loop ----
def train_model(model, train_loader, val_loader, epochs=EPOCHS, model_name="Model"):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)
    start = time.time()
    history = {"train_acc": [], "val_acc": [], "loss": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for mel, label in train_loader:
            mel, label = mel.to(DEVICE), label.to(DEVICE)
            optimizer.zero_grad()
            out  = model(mel)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(1) == label).sum().item()
            total      += label.size(0)
        val_acc, _, _ = evaluate(model, val_loader)
        train_acc = correct / total
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["loss"].append(total_loss / len(train_loader))
        if True:
            print(f"  [{model_name}] Epoch {epoch:3d} | "
            f"Loss: {total_loss/len(train_loader):.4f} | "
            f"Train: {train_acc:.3f} | Val: {val_acc:.3f}")
    elapsed = time.time() - start
    print(f"  [{model_name}] Training time: {elapsed:.1f}s")
    return elapsed, history

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for mel, label in loader:
            mel, label = mel.to(DEVICE), label.to(DEVICE)
            preds = model(mel).argmax(1)
            correct += (preds == label).sum().item()
            total   += label.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    return correct / total, all_preds, all_labels

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---- Main ----
if __name__ == "__main__":
    print("\n=== Loading Datasets ===")
    train_ds  = SpeechCommandsSubset(subset="training")
    val_ds    = SpeechCommandsSubset(subset="validation")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    cnn_model   = SmallCNN()
    trans_model = TinyAudioTransformer()

    print(f"\n=== Model Parameter Counts ===")
    print(f"CNN params        : {count_params(cnn_model):,}")
    print(f"Transformer params: {count_params(trans_model):,}")

    print("\n=== Training CNN ===")
    cnn_time, cnn_hist = train_model(cnn_model, train_loader, val_loader, model_name="CNN")

    print("\n=== Training Transformer ===")
    trans_time, trans_hist = train_model(trans_model, train_loader, val_loader, model_name="Transformer")

    # Final evaluation
    cnn_acc,   cnn_preds,   cnn_labels   = evaluate(cnn_model,   val_loader)
    trans_acc, trans_preds, trans_labels = evaluate(trans_model, val_loader)

    print("\n=== Results Summary ===")
    print(f"{'Model':<20} {'Accuracy':>10} {'Train Time':>12} {'Params':>12}")
    print("-" * 58)
    print(f"{'CNN':<20} {cnn_acc:>10.4f} {cnn_time:>10.1f}s {count_params(cnn_model):>12,}")
    print(f"{'Transformer':<20} {trans_acc:>10.4f} {trans_time:>10.1f}s {count_params(trans_model):>12,}")

    # ---- Plot 1: Training Curves ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = range(1, EPOCHS + 1)
    axes[0].plot(epochs_range, cnn_hist["val_acc"],   label="CNN Val", marker='o', markersize=3)
    axes[0].plot(epochs_range, trans_hist["val_acc"], label="Transformer Val", marker='s', markersize=3)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Validation Accuracy per Epoch"); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs_range, cnn_hist["loss"],   label="CNN Loss", marker='o', markersize=3)
    axes[1].plot(epochs_range, trans_hist["loss"], label="Transformer Loss", marker='s', markersize=3)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title("Training Loss per Epoch"); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig("lab31_training_curves.png", dpi=150)
    plt.show()
    print("Saved: lab31_training_curves.png")

    # ---- Plot 2: Confusion Matrix (best model) ----
    best_preds  = cnn_preds  if cnn_acc  >= trans_acc else trans_preds
    best_labels = cnn_labels if cnn_acc  >= trans_acc else trans_labels
    best_name   = "CNN"      if cnn_acc  >= trans_acc else "Transformer"
    cm = confusion_matrix(best_labels, best_preds)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix – {best_name} (Val Accuracy: {max(cnn_acc, trans_acc):.4f})")
    plt.tight_layout()
    plt.savefig("lab31_confusion_matrix.png", dpi=150)
    plt.show()
    print(f"Saved: lab31_confusion_matrix.png")
    print("\nDone! Lab 3.1 complete.")
