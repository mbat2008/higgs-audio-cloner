#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HIGGS_VENV:-$HOME/higgs-venv}"
FP8_DIR="${HIGGS_FP8_DIR:-$HOME/higgs-audio-v3-tts-4b-fp8}"

echo "========================================================"
echo "  Higgs Audio v3 Studio — Local Installer"
echo "========================================================"
echo ""

# 1. Check required system tools
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: ffmpeg is required for audio conversion & voice tuning."
  echo "Install it first, then re-run ./install.sh:"
  echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y ffmpeg"
  echo "  Arch/Manjaro:  sudo pacman -S ffmpeg"
  echo "  Fedora:        sudo dnf install -y ffmpeg"
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl is required. Please install curl and re-run."
  exit 1
fi

# 2. Install uv (fast Python version + package manager) if missing
if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  echo "[1/6] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

# 3. Create Python 3.12 venv (sglang-omni requires Python 3.11-3.12)
echo "[2/6] Setting up Python 3.12 virtual environment at $VENV..."
if [[ ! -d "$VENV" ]]; then
  "$UV_BIN" venv --python 3.12 --seed "$VENV"
fi

# 4. Install sglang-omni & Web Studio dependencies
echo "[3/6] Installing sglang-omni, PyTorch/CUDA, and Web Studio dependencies (a few GB, please wait)..."
"$UV_BIN" pip install --python "$VENV/bin/python" \
  sglang-omni huggingface_hub fastapi uvicorn httpx python-multipart

# Create CUDA lib64 & unversioned .so symlinks if bundled nvidia/cu13 exists (needed for Blackwell JIT kernels)
CU_DIR="$(find "$VENV"/lib/python*/site-packages/nvidia -maxdepth 2 -name "nvcc" 2>/dev/null | head -n 1 | xargs -r dirname | xargs -r dirname || true)"
if [[ -n "$CU_DIR" && -d "$CU_DIR/lib" ]]; then
  ln -sfn lib "$CU_DIR/lib64"
  (
    cd "$CU_DIR/lib"
    for f in lib*.so.*; do
      [[ -e "$f" ]] || continue
      base="${f%%.so.*}.so"
      [[ -e "$base" ]] || ln -s "$f" "$base"
    done
  )
fi

# 5. Download model weights & pre-quantize to FP8 (fits 100% on 8 GB+ NVIDIA GPUs!)
echo "[4/6] Downloading bosonai/higgs-audio-v3-tts-4b weights (~9.3 GB)..."
"$VENV/bin/hf" download bosonai/higgs-audio-v3-tts-4b

echo "[5/6] Pre-quantizing transformer weights to FP8 at $FP8_DIR (~45 seconds)..."
if [[ ! -f "$FP8_DIR/model.safetensors" ]]; then
  HIGGS_FP8_DIR="$FP8_DIR" "$VENV/bin/python" "$STUDIO_DIR/quantize_fp8.py"
else
  echo "      FP8 checkpoint already exists at $FP8_DIR, skipping."
fi

# 6. Install desktop app shortcut & CLI command
echo "[6/6] Installing desktop app launcher and 'higgs-studio' command..."
chmod +x "$STUDIO_DIR/start.sh" "$STUDIO_DIR/launch-app.sh" "$STUDIO_DIR/stop.sh" "$STUDIO_DIR/quantize_fp8.py"
mkdir -p "$HOME/.local/share/applications" "$HOME/.local/bin"

cat > "$HOME/.local/share/applications/higgs-audio-studio.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Higgs Audio v3 Studio
GenericName=AI Voice & TTS Studio
Comment=Local FP8 Higgs Audio v3 TTS & Voice Cloning Studio
Exec=$STUDIO_DIR/launch-app.sh
Icon=$STUDIO_DIR/assets/icon.svg
Terminal=false
Categories=AudioVideo;Audio;
StartupNotify=true
StartupWMClass=HiggsAudioStudio
Actions=StopServer;CpuMode;

[Desktop Action StopServer]
Name=Stop Server (Free GPU VRAM)
Exec=$STUDIO_DIR/stop.sh

[Desktop Action CpuMode]
Name=Launch in CPU Fallback Mode
Exec=$STUDIO_DIR/launch-app.sh --cpu
EOF

chmod +x "$HOME/.local/share/applications/higgs-audio-studio.desktop"
ln -sfn "$STUDIO_DIR/launch-app.sh" "$HOME/.local/bin/higgs-studio"
update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
kbuildsycoca6 2>/dev/null || kbuildsycoca5 2>/dev/null || true

echo ""
echo "========================================================"
echo "  Installation Complete!"
echo "========================================================"
echo "  Open 'Higgs Audio v3 Studio' from your App Menu,"
echo "  or run:  $STUDIO_DIR/launch-app.sh"
echo "  (Web UI: http://localhost:7860)"
echo "========================================================"
