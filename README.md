# PADL Module 3 – Multimodal, Signal & Audio ML
## Struktur Project

```
padl_m3/
├── requirements.txt
├── README.md
├── lab31/
│   └── lab31_audio_classification.py   # CNN vs Transformer untuk audio
├── lab32/
│   └── lab32_whisper_asr.py            # ASR dengan Whisper
├── lab33/
│   └── lab33_forecasting.py            # Time-series forecasting
├── lab34/
│   └── lab34_multimodal_fusion.py      # Image + Metadata fusion
└── lab35/
    └── lab35_voice_cloning.py          # Voice cloning Qwen3-TTS
```

## Setup (lakukan sekali)

```bash
# 1. Buat virtual environment (opsional tapi disarankan)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install semua dependencies
pip install -r requirements.txt
```

## Cara Menjalankan

### Lab 3.1 – Audio Classification
```bash
cd lab31
python lab31_audio_classification.py
# Dataset SpeechCommands (~2GB) akan otomatis didownload ke ./data
# Output: lab31_training_curves.png, lab31_confusion_matrix.png
```

### Lab 3.2 – Whisper ASR
```bash
cd lab32
# Siapkan file my_speech.wav (rekam sendiri, 5-10 detik)
python lab32_whisper_asr.py
# Output: lab32_mel_spectrogram.png, lab32_mel_annotated.png
```

### Lab 3.3 – Time-Series Forecasting
```bash
cd lab33
python lab33_forecasting.py
# Tidak perlu download dataset, semua synthetic
# Output: lab33_series_overview.png, lab33_mse_comparison.png, lab33_actual_vs_predicted.png
```

### Lab 3.4 – Multimodal Fusion
```bash
cd lab34
python lab34_multimodal_fusion.py
# Dataset CIFAR-10 (~170MB) akan otomatis didownload
# Output: lab34_accuracy_curves.png, lab34_per_class_accuracy.png, lab34_summary.png
```

### Lab 3.5 – Voice Cloning
```bash
cd lab35
# Mode 1: Demo (tanpa download model besar)
python lab35_voice_cloning.py   # pilih "1"

# Mode 3: Clone voice sungguhan (butuh ~5GB download + GPU)
python lab35_voice_cloning.py   # pilih "3"
# Disarankan pakai Google Colab Pro dengan GPU A100
```

## Spesifikasi Minimum

| Lab  | RAM  | Storage | GPU     | Waktu (CPU) |
|------|------|---------|---------|-------------|
| 3.1  | 4GB  | 3GB     | Opsional| ~30 menit   |
| 3.2  | 2GB  | 500MB   | Opsional| ~5 menit    |
| 3.3  | 1GB  | —       | Tidak   | ~2 menit    |
| 3.4  | 4GB  | 1GB     | Opsional| ~20 menit   |
| 3.5  | 16GB | 6GB     | **Wajib**| N/A        |

## Catatan Etika (Lab 3.5)
- Hanya clone suara dengan **izin tertulis eksplisit**
- Jangan gunakan untuk impersonasi atau penipuan
- Pelanggaran dapat melanggar hukum tentang deepfake di berbagai negara
