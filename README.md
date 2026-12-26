# Higgs Audio v3 Studio

A local web & desktop studio wrapping **Boson AI's `higgs-audio-v3-tts-4b`** via **SGLang-Omni**, pre-quantized to **FP8** so it runs 100% on an **8 GB+ NVIDIA GPU** (with automatic CPU fallback).

## Features
- **43 Official Inline Acting Tags** — click to insert emotions, styles (`whispering`, `shouting`, `singing`), prosody/pauses, and sound effects (`laughter`, `sigh`, `cough`, etc.).
- **Custom Voice Cloning & Editing** — upload a single clip, multiple clips, a **`.zip` archive of voice samples** (with optional matching `.txt` transcripts), or record directly from your mic. Automatically trims silence, converts to 24 kHz mono WAV, and stitches a clean master reference.
- **Voice Tuning** — adjust Pitch (`-12..+12 st`), Speed (`0.5x..2.0x`), Gain (`-12..+12 dB`), and auto-prepended style/emotion tags per voice or per clip.
- **Live Streaming Progress Bar & GPU Monitor** — real-time synthesis progress (`%`, audio seconds generated, speed `x RT`) and live VRAM readout.
- **Desktop App Wrapper** — launches as a standalone app window and includes a one-click **Stop Server** button to free GPU VRAM.

## Requirements
- **OS:** Linux (or Windows via **WSL2** with NVIDIA GPU passthrough)
- **GPU:** NVIDIA GPU with **8 GB+ VRAM** (RTX 40xx / 50xx recommended for native FP8; older GPUs or no GPU can use `--cpu` fallback with 16 GB RAM)
- **Tools:** `ffmpeg`, `curl`
- **Disk Space:** ~25 GB free (PyTorch/CUDA venv + model weights + FP8 checkpoint)

## Quick Install (One Command)

1. Unzip this folder anywhere (e.g. `~/higgs-audio-studio`) and open a terminal inside it:
   ```bash
   cd higgs-audio-studio
   chmod +x install.sh
   ./install.sh
   ```
   *(First install downloads PyTorch/CUDA and the 9.3 GB model weights, then quantizes them to FP8 locally—usually takes 10–15 minutes depending on internet speed.)*

2. **Launch the app:**
   - Open **Higgs Audio v3 Studio** from your Start Menu / App Launcher, **or**
   - Run:
     ```bash
     ./launch-app.sh
     ```
   - Or run directly in a terminal (great for WSL2):
     ```bash
     ./start.sh
     ```
     Then open **http://localhost:7860** in your browser.
   - *(On the very first speech generation, FlashInfer compiles two small JIT kernels for your GPU—takes ~2 minutes once, then cached forever!)*

3. **Stop & Free GPU VRAM:**
   - Click **Stop Server** in the top-right corner of the app, **or** run `./stop.sh`.

## CPU-Only Mode (No GPU / Low VRAM)
```bash
./start.sh --cpu
```

## License Note
Model weights (`bosonai/higgs-audio-v3-tts-4b`) are governed by the **Boson Higgs Audio v3 Research and Non-Commercial License** — for personal/research/non-commercial use only.
