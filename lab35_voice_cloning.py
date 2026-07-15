"""
Lab 3.5 – Voice Cloning: Clone Your Own Voice with Qwen3-TTS
PADL Module 3 – Multimodal Learning, Signal Processing, and Audio

Install:
  pip install torch torchaudio transformers>=4.51.0 soundfile accelerate

Jalankan: python lab35_voice_cloning.py

CATATAN ETIKA:
  - Hanya clone suara diri sendiri atau teman yang sudah memberi izin tertulis.
  - Jangan gunakan untuk penipuan atau impersonasi.
"""

import torch
import torchaudio
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 24000  # Qwen3-TTS output sample rate
MODEL_NAME  = "Qwen/Qwen3-TTS"

print(f"Device: {DEVICE}")
print(f"Model : {MODEL_NAME}")

# ========================================================
# STEP 0: Check GPU memory
# ========================================================
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
    if vram_gb < 8:
        print("WARNING: <8GB VRAM — consider using float8 or CPU offload.")
else:
    print("Running on CPU (akan lebih lambat ~10-30x dibanding GPU)")

# ========================================================
# STEP 1: Record / prepare reference audio
# ========================================================
def record_audio_colab(duration_sec=10):
    """
    Gunakan di Google Colab untuk merekam suara via browser.
    Paste kode ini di Colab cell terpisah.
    """
    colab_js = f"""
    const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));
    const b64   = (buf) => {{ 
        var bin = ''; var bytes = new Uint8Array(buf);
        for (var i=0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
        return window.btoa(bin);
    }};
    async function recordAudio(seconds) {{
        const stream   = await navigator.mediaDevices.getUserMedia({{audio: true}});
        const recorder = new MediaRecorder(stream);
        const chunks   = [];
        recorder.ondataavailable = e => chunks.push(e.data);
        recorder.start();
        await sleep(seconds * 1000);
        recorder.stop();
        await sleep(500);
        const blob = new Blob(chunks);
        const buf  = await blob.arrayBuffer();
        google.colab.kernel.invokeFunction('notebook.set_audio', [b64(buf)], {{}});
    }}
    recordAudio({duration_sec});
    """
    return colab_js

def generate_dummy_reference(path="my_reference.wav", duration=5):
    """Buat dummy reference audio jika tidak ada rekaman asli."""
    sr    = 16000
    t     = np.linspace(0, duration, int(sr * duration))
    # Mixture of frequencies to simulate voice
    sig   = (0.4 * np.sin(2 * np.pi * 180 * t)   # F0 ~180Hz (male voice)
           + 0.2 * np.sin(2 * np.pi * 360 * t)
           + 0.15 * np.sin(2 * np.pi * 540 * t)
           + 0.05 * np.random.randn(len(t)))
    sig   = (sig / np.max(np.abs(sig)) * 0.8).astype(np.float32)
    sf.write(path, sig, sr)
    print(f"  Generated dummy reference: {path} ({duration}s)")
    return path

def visualize_audio(path, title="Audio Waveform", save_path=None):
    """Plot waveform dari file audio."""
    data, sr = sf.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    t = np.linspace(0, len(data) / sr, len(data))
    plt.figure(figsize=(10, 3))
    plt.plot(t, data, linewidth=0.5, color="steelblue")
    plt.xlabel("Time (s)"); plt.ylabel("Amplitude")
    plt.title(title); plt.grid(True, alpha=0.4); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    plt.show()
    print(f"  [{path}] SR={sr}Hz | Duration={len(data)/sr:.2f}s | "
          f"Max Amp={np.max(np.abs(data)):.3f}")

# ========================================================
# STEP 2: Load Qwen3-TTS model
# ========================================================
def load_model():
    """Load Qwen3-TTS model dan processor dari HuggingFace."""
    from transformers import Qwen2_5OmniForConditionalGeneration, AutoProcessor
    print(f"\nLoading {MODEL_NAME}...")
    print("(First run downloads ~5GB — gunakan Google Colab Pro dengan GPU A100)")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto"
    )
    model.eval()
    print("Model loaded successfully!")
    return model, processor

# ========================================================
# STEP 3: Basic TTS (no voice cloning)
# ========================================================
def basic_tts(model, processor, text, output_path="output_basic.wav"):
    """Synthesize speech dengan default speaker voice."""
    inputs = processor(text=text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        audio_tokens = model.generate(**inputs, max_new_tokens=2048)
    audio_np = processor.decode_audio(audio_tokens[0])
    sf.write(output_path, audio_np, SAMPLE_RATE)
    print(f"Saved basic TTS: {output_path}")
    return audio_np

# ========================================================
# STEP 4: Voice Cloning (zero-shot)
# ========================================================
def clone_voice(model, processor, text, reference_audio_path,
                output_path="output_cloned.wav"):
    """
    Clone suara dari reference_audio_path dan synthesize text
    dalam suara tersebut. Zero-shot: tidak perlu fine-tuning.

    Args:
        model              : Qwen3-TTS model
        processor          : AutoProcessor
        text               : Teks yang akan di-synthesize
        reference_audio_path: Path ke file .wav reference (3-30 detik)
        output_path        : Output .wav path
    """
    # Load & resample reference audio ke 16kHz (speaker encoder input)
    ref_waveform, ref_sr = torchaudio.load(reference_audio_path)
    if ref_sr != 16000:
        ref_waveform = torchaudio.functional.resample(ref_waveform, ref_sr, 16000)
    ref_waveform = ref_waveform.mean(dim=0)  # stereo -> mono

    # Build multimodal conversation prompt
    conversation = [
        {
            "role": "system",
            "content": [{
                "type": "text",
                "text": ("You are a helpful voice assistant. "
                         "Clone the speaker's voice from the provided audio "
                         "and synthesize the given text in that voice.")
            }]
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": ref_waveform.numpy()},
                {"type": "text",  "text": f"Please synthesize the following text in the same voice: {text}"}
            ]
        }
    ]

    inputs = processor.apply_chat_template(
        conversation, tokenize=True, return_tensors="pt",
        add_generation_prompt=True
    ).to(DEVICE)

    with torch.no_grad():
        audio_tokens = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=True,
            temperature=0.7,
        )

    audio_np = processor.decode_audio(audio_tokens[0])
    sf.write(output_path, audio_np, SAMPLE_RATE)
    print(f"Cloned voice saved: {output_path}")
    return audio_np

# ========================================================
# STEP 5: Batch cloning
# ========================================================
def batch_clone(model, processor, speakers: dict, text: str):
    """
    Clone beberapa speaker sekaligus.

    Args:
        speakers: dict {name: reference_audio_path}
        text    : Teks yang di-synthesize untuk semua speaker
    """
    results = {}
    for name, ref_path in speakers.items():
        print(f"\nCloning voice for: {name}")
        out_path = f"cloned_{name.lower()}.wav"
        audio = clone_voice(model, processor, text,
                            reference_audio_path=ref_path,
                            output_path=out_path)
        results[name] = out_path
        print(f"  -> Saved: {out_path}")
    return results

# ========================================================
# STEP 6: Compare reference vs cloned waveform
# ========================================================
def compare_waveforms(reference_path, cloned_path, save_path="lab35_waveform_comparison.png"):
    """Visualisasi side-by-side: reference vs cloned."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    for ax, path, title, color in [
        (axes[0], reference_path, "Reference Audio (Original Speaker)", "steelblue"),
        (axes[1], cloned_path,    "Cloned Audio (Synthesized)",         "darkorange"),
    ]:
        data, sr = sf.read(path)
        if data.ndim > 1: data = data.mean(axis=1)
        t = np.linspace(0, len(data) / sr, len(data))
        ax.plot(t, data, linewidth=0.4, color=color)
        ax.set_title(title)
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved comparison: {save_path}")

# ========================================================
# MAIN
# ========================================================
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PADL Module 3 – Lab 3.5: Voice Cloning")
    print("="*55)
    print("\nSelect mode:")
    print("  1 - Demo (gunakan dummy audio, tidak load model besar)")
    print("  2 - Basic TTS (default voice, load Qwen3-TTS)")
    print("  3 - Clone single voice")
    print("  4 - Clone multiple voices (batch)")
    mode = input("\nEnter 1/2/3/4: ").strip()

    if mode == "1":
        # ---- DEMO MODE: visualize only, no model needed ----
        print("\n--- DEMO MODE ---")
        ref_path = "my_reference.wav"
        if not os.path.exists(ref_path):
            generate_dummy_reference(ref_path, duration=10)

        # Simulate a "cloned" version (just pitch-shifted copy for demo)
        ref_data, sr = sf.read(ref_path)
        dummy_clone  = ref_data * 0.85 + np.random.randn(len(ref_data)) * 0.01
        sf.write("cloned_demo.wav", dummy_clone.astype(np.float32), sr)

        visualize_audio(ref_path, "Reference Waveform", "lab35_reference_waveform.png")
        compare_waveforms(ref_path, "cloned_demo.wav")
        print("\nDemo complete! Untuk cloning sungguhan, gunakan mode 2/3/4")
        print("dengan Google Colab Pro (GPU) untuk performa optimal.")

    elif mode in ["2", "3", "4"]:
        try:
            model, processor = load_model()
        except ImportError:
            print("ERROR: transformers>=4.51.0 tidak ditemukan.")
            print("Install: pip install transformers>=4.51.0")
            exit(1)

        if mode == "2":
            text = input("Enter text to synthesize: ").strip()
            basic_tts(model, processor, text)

        elif mode == "3":
            text     = input("Enter text to synthesize: ").strip()
            ref_path = input("Enter reference audio path (.wav): ").strip()
            if not os.path.exists(ref_path):
                print(f"File not found: {ref_path}. Generating dummy...")
                generate_dummy_reference(ref_path)
            clone_voice(model, processor, text, ref_path)
            compare_waveforms(ref_path, "output_cloned.wav")

        elif mode == "4":
            text = input("Enter text for all speakers: ").strip()
            n    = int(input("How many speakers? ").strip())
            speakers = {}
            for i in range(n):
                name     = input(f"Speaker {i+1} name: ").strip()
                ref_path = input(f"Reference audio for {name}: ").strip()
                if not os.path.exists(ref_path):
                    generate_dummy_reference(ref_path)
                speakers[name] = ref_path
            batch_clone(model, processor, speakers, text)
    else:
        print("Invalid option.")

    print("\n--- Lab 3.5 complete! ---")
    print("Ethical reminder: Only clone voices with explicit written consent.")
