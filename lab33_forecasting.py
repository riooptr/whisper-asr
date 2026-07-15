"""
Lab 3.3 – Time-Series Forecasting: Baselines vs. Transformer
PADL Module 3 – Multimodal Learning, Signal Processing, and Audio

Jalankan: python lab33_forecasting.py
Semua data di-generate secara synthetic — tidak perlu download.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time

torch.manual_seed(42)
np.random.seed(42)

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW  = 50    # look-back window
HORIZON = 10    # forecast horizon
EPOCHS  = 80
LR      = 1e-3

print(f"Device: {DEVICE}")

# ========================================================
# 1. Generate synthetic time series
# ========================================================
T_total = 600
t       = np.arange(T_total)
series  = (np.sin(2 * np.pi * t / 50)           # main sine wave
           + 0.5 * np.sin(2 * np.pi * t / 25)   # harmonic
           + 0.01 * t                            # linear trend
           + np.random.randn(T_total) * 0.3)     # noise
series  = (series - series.mean()) / series.std()

plt.figure(figsize=(12, 3))
plt.plot(t, series, linewidth=0.8, color="steelblue")
plt.axvline(x=int(0.8 * T_total), color="red", linestyle="--", label="Train/Val split")
plt.xlabel("Timestep"); plt.ylabel("Normalized Value")
plt.title("Synthetic Time Series (Sine + Trend + Noise)")
plt.legend(); plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("lab33_series_overview.png", dpi=150)
plt.show()
print("Saved: lab33_series_overview.png")

# ========================================================
# 2. Sliding window dataset
# ========================================================
def make_dataset(series, window, horizon):
    X, Y = [], []
    for i in range(len(series) - window - horizon):
        X.append(series[i : i + window])
        Y.append(series[i + window : i + window + horizon])
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)  # (N, W, 1)
    Y = torch.tensor(np.array(Y), dtype=torch.float32)                # (N, H)
    return X, Y

X, Y   = make_dataset(series, WINDOW, HORIZON)
split  = int(0.8 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_val,   Y_val   = X[split:], Y[split:]
print(f"\nDataset: {len(X_train)} train, {len(X_val)} val samples")

# ========================================================
# 3. Baseline: Naive (last value repeated)
# ========================================================
def naive_forecast(X_val, horizon):
    return X_val[:, -1, 0].unsqueeze(1).expand(-1, horizon)

naive_pred = naive_forecast(X_val, HORIZON)
naive_mse  = ((naive_pred - Y_val) ** 2).mean().item()
print(f"\nNaive MSE: {naive_mse:.6f}")

# ========================================================
# 4. Baseline: Moving Average
# ========================================================
def moving_average_forecast(X_val, window=10, horizon=HORIZON):
    ma = X_val[:, -window:, 0].mean(dim=1, keepdim=True).expand(-1, horizon)
    return ma

ma_pred = moving_average_forecast(X_val)
ma_mse  = ((ma_pred - Y_val) ** 2).mean().item()
print(f"Moving Average MSE: {ma_mse:.6f}")

# ========================================================
# 5. Model A: Small 1D-CNN
# ========================================================
class CNN1DForecaster(nn.Module):
    def __init__(self, window=WINDOW, horizon=HORIZON):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, horizon)
        )
    def forward(self, x):
        return self.net(x.permute(0, 2, 1))  # (B, W, 1) -> (B, 1, W)

# ========================================================
# 6. Model B: Minimal Transformer Forecaster
# ========================================================
class TransformerForecaster(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2,
                 window=WINDOW, horizon=HORIZON):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb    = nn.Embedding(window, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head     = nn.Linear(d_model, horizon)

    def forward(self, x):
        B, W, _ = x.shape
        x   = self.input_proj(x)
        pos = torch.arange(W, device=x.device)
        x   = x + self.pos_emb(pos).unsqueeze(0)
        x   = self.encoder(x)
        x   = x[:, -1, :]   # use last token representation
        return self.head(x)

# ========================================================
# 7. Training utility
# ========================================================
def train_forecaster(model, X_tr, Y_tr, X_v, Y_v, epochs=EPOCHS, name="Model"):
    opt     = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.to(DEVICE)
    X_tr, Y_tr = X_tr.to(DEVICE), Y_tr.to(DEVICE)
    X_v,  Y_v  = X_v.to(DEVICE),  Y_v.to(DEVICE)
    start      = time.time()
    history    = []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_tr)
        loss = loss_fn(pred, Y_tr)
        loss.backward()
        opt.step()
        scheduler.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_v), Y_v).item()
            history.append((ep, loss.item(), val_loss))
            print(f"  [{name}] Epoch {ep:3d} | "
                  f"Train MSE: {loss.item():.6f} | Val MSE: {val_loss:.6f}")
    elapsed = time.time() - start
    model.eval()
    with torch.no_grad():
        final_val = loss_fn(model(X_v), Y_v).item()
    print(f"  [{name}] Done in {elapsed:.1f}s | Final Val MSE: {final_val:.6f}")
    return final_val, history, elapsed

# ========================================================
# 8. Run experiments
# ========================================================
cnn_model   = CNN1DForecaster()
trans_model = TransformerForecaster()

print(f"\nCNN params        : {sum(p.numel() for p in cnn_model.parameters()):,}")
print(f"Transformer params: {sum(p.numel() for p in trans_model.parameters()):,}")

print("\n--- Training 1D-CNN ---")
cnn_mse, cnn_hist, cnn_time = train_forecaster(
    cnn_model, X_train, Y_train, X_val, Y_val, name="CNN")

print("\n--- Training Transformer ---")
trans_mse, trans_hist, trans_time = train_forecaster(
    trans_model, X_train, Y_train, X_val, Y_val, name="Transformer")

# ========================================================
# 9. Results
# ========================================================
print(f"\n{'='*50}")
print(f"{'Model':<20} {'Val MSE':>10} {'Train Time':>12}")
print("-" * 45)
print(f"{'Naive':<20} {naive_mse:>10.6f} {'—':>12}")
print(f"{'Moving Average':<20} {ma_mse:>10.6f} {'—':>12}")
print(f"{'1D-CNN':<20} {cnn_mse:>10.6f} {cnn_time:>10.1f}s")
print(f"{'Transformer':<20} {trans_mse:>10.6f} {trans_time:>10.1f}s")

# ========================================================
# 10. Plots
# ========================================================
# Plot A: MSE bar chart
models_mse = [naive_mse, ma_mse, cnn_mse, trans_mse]
model_names = ["Naive", "Moving\nAverage", "1D-CNN", "Transformer"]
colors = ["#e74c3c", "#e67e22", "#3498db", "#2ecc71"]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(model_names, models_mse, color=colors, edgecolor="black", linewidth=0.7)
ax.bar_label(bars, labels=[f"{v:.5f}" for v in models_mse], padding=3, fontsize=9)
ax.set_ylabel("Validation MSE (lower = better)")
ax.set_title("Forecasting Model Comparison — Validation MSE")
ax.grid(True, axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("lab33_mse_comparison.png", dpi=150)
plt.show()
print("Saved: lab33_mse_comparison.png")

# Plot B: Actual vs Predicted (best model)
best_model = cnn_model if cnn_mse <= trans_mse else trans_model
best_name  = "1D-CNN" if cnn_mse <= trans_mse else "Transformer"

best_model.eval()
with torch.no_grad():
    sample_input  = X_val[:30].to(DEVICE)
    sample_pred   = best_model(sample_input).cpu().numpy()
sample_actual = Y_val[:30].numpy()

fig, ax = plt.subplots(figsize=(14, 4))
for i in range(5):
    x_base = i * (WINDOW + HORIZON)
    ax.plot(range(x_base, x_base + HORIZON), sample_actual[i*6],
            "b-o", markersize=3, label="Actual" if i == 0 else "")
    ax.plot(range(x_base, x_base + HORIZON), sample_pred[i*6],
            "r--s", markersize=3, label=f"{best_name} Predicted" if i == 0 else "")
    ax.axvline(x=x_base, color="gray", linestyle=":", alpha=0.5)
ax.set_xlabel("Timestep"); ax.set_ylabel("Normalized Value")
ax.set_title(f"Actual vs Predicted — {best_name} (Val MSE: {min(cnn_mse, trans_mse):.6f})")
ax.legend(); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("lab33_actual_vs_predicted.png", dpi=150)
plt.show()
print("Saved: lab33_actual_vs_predicted.png")
print("\nLab 3.3 complete!")
