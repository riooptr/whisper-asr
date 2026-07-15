"""
Lab 3.2 – ASR with Whisper: Transcription and Attention Visualization
PADL Module 3 – Multimodal Learning, Signal Processing, and Audio

Install dulu: pip install openai-whisper torchaudio matplotlib soundfile
Jalankan: python lab32_whisper_asr.py

Siapkan file audio sendiri atau gunakan sample yang tersedia.
"""

import whisper
import torchaudio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import os
import warnings
warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ========================================================
# HELPER: Generate a simple test tone jika tidak ada file audio
# ========================================================
def generate_test_audio(path="test_audio.wav", duration=3, sr=16000, freq=440):
    """Buat file audio test (sine wave) jika belum ada file rekaman."""
    t      = np.linspace(0, duration, int(sr * duration))
    signal = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    import soundfile as sf
    sf.write(path, signal, sr)
    print(f"  Generated test audio: {path} ({duration}s, {freq}Hz tone)")

# ========================================================
# 1. Load model
# ========================================================
print("\n=== Step 1: Loading Whisper tiny model ===")
print("(First run will download ~75MB)")
model = whisper.load_model("tiny", device=DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Whisper tiny loaded. Parameters: {n_params:,}")

# ========================================================
# 2. Prepare audio files
# ========================================================
AUDIO_FILE = "my_speech.wav"
if not os.path.exists(AUDIO_FILE):
    print(f"\nFile '{AUDIO_FILE}' tidak ditemukan.")
    print("Membuat test audio...")
    generate_test_audio(AUDIO_FILE, duration=5)

# ========================================================
# 3. Transcribe
# ========================================================
print(f"\n=== Step 2: Transcribing {AUDIO_FILE} ===")
result = model.transcribe(AUDIO_FILE, language="en", verbose=False)
print(f"Transcription : {result['text']}")
print(f"Language      : {result['language']}")

# ========================================================
# 4. Mel Spectrogram visualization
# ========================================================
print("\n=== Step 3: Visualizing Mel Spectrogram ===")
audio = whisper.load_audio(AUDIO_FILE)
audio = whisper.pad_or_trim(audio)
mel   = whisper.log_mel_spectrogram(audio)  # (80, 3000)

plt.figure(figsize=(13, 4))
plt.imshow(mel.numpy(), aspect="auto", origin="lower", cmap="viridis",
           extent=[0, mel.shape[1] * 10 / 1000, 0, 80])  # x = ms
plt.colorbar(label="Log Mel Energy (dB)")
plt.xlabel("Time (ms)")
plt.ylabel("Mel Frequency Bins (0 = low, 79 = high)")
plt.title(f"Mel-Spectrogram of: {AUDIO_FILE}")
plt.tight_layout()
plt.savefig("lab32_mel_spectrogram.png", dpi=150)
plt.show()
print("Saved: lab32_mel_spectrogram.png")

# ========================================================
# 5. Word-level timestamps
# ========================================================
print("\n=== Step 4: Word-level Timestamps ===")
result_ts = model.transcribe(AUDIO_FILE, word_timestamps=True)
words_data = []
for segment in result_ts["segments"]:
    for word_info in segment.get("words", []):
        word  = word_info["word"].strip()
        start = word_info["start"]
        end   = word_info["end"]
        words_data.append((word, start, end))
        print(f"  '{word:<15}' [{start:.2f}s – {end:.2f}s]")

# Annotate spectrogram with words
if words_data:
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.imshow(mel.numpy(), aspect="auto", origin="lower", cmap="viridis",
              extent=[0, mel.shape[1] * 10 / 1000, 0, 80])
    colors = plt.cm.Set2(np.linspace(0, 1, len(words_data)))
    for i, (word, start, end) in enumerate(words_data):
        x0 = start * 1000; x1 = end * 1000
        ax.axvspan(x0, x1, alpha=0.3, color=colors[i])
        ax.text((x0 + x1) / 2, 75, word, ha="center", fontsize=8,
                color="white", fontweight="bold")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Mel Bins")
    ax.set_title("Mel Spectrogram with Word Timestamps")
    plt.tight_layout()
    plt.savefig("lab32_mel_annotated.png", dpi=150)
    plt.show()
    print("Saved: lab32_mel_annotated.png")

# ========================================================
# 6. Multi-clip comparison: English vs Indonesian vs Noisy
# ========================================================
print("\n=== Step 5: Multi-clip Transcription ===")
test_clips = {
    "english_sample.wav" : "en",
    "indonesian_sample.wav": "id",
    "noisy_sample.wav"   : None,   # auto-detect
}

# Buat synthetic clips jika belum ada
import soundfile as sf

# Buat indonesian-sounding tone (just for structure demo)
for fname in test_clips:
    if not os.path.exists(fname):
        generate_test_audio(fname, duration=3)

for path, lang_hint in test_clips.items():
    try:
        kwargs = {"language": lang_hint} if lang_hint else {}
        res = model.transcribe(path, **kwargs)
        print(f"  [{path}] lang={res['language']} -> '{res['text'].strip()}'")
    except Exception as e:
        print(f"  [{path}] Error: {e}")

# ========================================================
# 7. Comparison: Whisper tiny vs base (parameter count)
# ========================================================
print("\n=== Step 6: Model Size Comparison ===")
models_info = {
    "tiny"  : whisper.load_model("tiny"),
    "base"  : whisper.load_model("base"),
}
print(f"\n{'Model':<10} {'Params':>12} {'Encoder Layers':>16}")
print("-" * 42)
for name, m in models_info.items():
    params = sum(p.numel() for p in m.parameters())
    enc_layers = len(m.encoder.blocks)
    print(f"  {name:<8} {params:>12,} {enc_layers:>16}")

print("\nLab 3.2 complete!")
print("Output files: lab32_mel_spectrogram.png, lab32_mel_annotated.png")
