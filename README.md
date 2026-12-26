# Higgs Audio v3 Studio (Chiaki Native)

A local web & desktop TTS studio powered by the fine-tuned **`mbat2008/chiaki-higgs-v3-native`** model served via **SGLang-Omni**, automatically pre-quantized from BF16 to **FP8** on CPU so it runs 100% on an **8 GB+ NVIDIA GPU** (with automatic CPU fallback).

## Features
- **Fine-Tuned Native Chiaki Model (`mbat2008/chiaki-higgs-v3-native`)** — downloaded from Hugging Face into `./models/chiaki-higgs-v3-native` and quantized on CPU (backbone linear layers in FP8, audio codec/embeddings kept in BF16) to `./models/chiaki-higgs-v3-tts-4b-fp8`.
- **43 Official Inline Acting Tags** — click to insert emotions, styles (`whispering`, `shouting`, `singing`), prosody/pauses, and sound effects (`laughter`, `sigh`, `cough`, etc.).
- **Dynamic Mood-Matched Reference Library** — upload a single clip, multiple clips, a `.zip` archive of voice samples, or build a Whisper-transcribed, mood-indexed 24 kHz reference library (`build_chiaki_library.py`) that automatically picks the best matching clip (`sleepy_casual`, `focused_gaming`, `serious_trial`, `soft_emotional`).
- **Anti-Stutter Sampling & Clean Text Chunking** — tuned sampling defaults (`temperature=0.65`, `top_p=0.88`, `repetition_penalty=1.15`), automatic ellipsis/em-dash normalization, 2–3 sentence chunking (≤380 chars, period-terminated), locked reference conditioning across chunks, and click-free PCM stitching.
- **Voice Tuning & Live GPU Monitor** — adjust Reference Mood, Pitch, Speed, Gain, and monitor real-time synthesis progress & GPU VRAM.

## Requirements
- **OS:** Ubuntu / Debian or CachyOS / Arch Linux (works cleanly under Bash, Zsh, or Fish)
- **GPU:** NVIDIA GPU with **8 GB+ VRAM** (or CPU fallback with `./start.sh --cpu`)
- **Disk Space:** ~25 GB free (Python/CUDA venv + BF16 download + FP8 checkpoint)

## Setup (Ubuntu & CachyOS / Arch)

`setup.sh` auto-detects your distro via `/etc/os-release`, installs the right system packages (`apt` on Ubuntu/Debian, `pacman` on CachyOS/Arch), removes any older stock model weights, downloads `mbat2008/chiaki-higgs-v3-native` from Hugging Face, and quantizes it to FP8 for 8 GB VRAM.

### 1. Clone & Run Setup
```bash
git clone https://github.com/mbat2008/higgs-audio-cloner.git higgs-audio-studio
cd higgs-audio-studio
chmod +x setup.sh
./setup.sh
```

*(Optional: if you have a Hugging Face token for faster downloads or private mirrors, set `export HF_TOKEN="hf_..."` in Bash/Zsh or `set -x HF_TOKEN "hf_..."` in Fish, or run `~/higgs-venv/bin/hf auth login` before `./setup.sh`.)*

### What `setup.sh` Installs per Distro
- **Ubuntu / Debian (`apt`):** `ffmpeg`, `git`, `curl`, `python3`, `python3-venv`, `libsndfile1`, `build-essential`
- **CachyOS / Arch (`pacman`):** `ffmpeg`, `git`, `curl`, `python`, `libsndfile`, `base-devel`

*(Pass `./setup.sh --skip-system-deps` if you already have these installed and want to skip `sudo`.)*

### 3. Launch the Studio
- Open **Higgs Audio v3 Studio** from your App Menu, **or** run:
  ```bash
  ./launch-app.sh
  ```
- Or run in the foreground in a terminal:
  ```bash
  ./start.sh
  ```
  Then open **http://localhost:7860** in your browser.

- **Stop & Free GPU VRAM:** Click **Stop Server** in the UI or run `./stop.sh`.

## Updating
Pull the latest code, pull the new `mbat2008/chiaki-higgs-v3-native` model (automatically deleting older stock weights), and restart:
```bash
cd higgs-audio-studio
./stop.sh
git pull
./setup.sh --skip-system-deps
./launch-app.sh
```

## Building a Dynamic Reference Library
Extract, convert (24 kHz mono WAV), quality-filter (5–12s clean clips), Whisper-transcribe, and mood-tag a character voice `.zip` archive:
```bash
~/higgs-venv/bin/python build_chiaki_library.py --zip /path/to/voicelines.zip
```

## CPU-Only Mode (No GPU / Low VRAM)
```bash
./start.sh --cpu
```
