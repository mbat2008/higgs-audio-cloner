#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HIGGS_VENV:-$HOME/higgs-venv}"
MODELS_DIR="${HIGGS_MODELS_DIR:-$STUDIO_DIR/models}"
SOURCE_REPO="${HIGGS_SOURCE_REPO:-mbat2008/chiaki-higgs-v3-native}"
BF16_DIR="${HIGGS_BF16_DIR:-$MODELS_DIR/chiaki-higgs-v3-native}"
FP8_DIR="${HIGGS_FP8_DIR:-$MODELS_DIR/chiaki-higgs-v3-tts-4b-fp8}"
SKIP_SYSTEM_DEPS=0

for arg in "$@"; do
  if [[ "$arg" == "--skip-system-deps" ]]; then
    SKIP_SYSTEM_DEPS=1
  fi
done

echo "========================================================"
echo "  Higgs Audio v3 Studio — Unified Setup (Ubuntu / CachyOS)"
echo "========================================================"
echo ""

# 1. Detect Linux distribution and install system dependencies
install_system_deps() {
  if [[ "$SKIP_SYSTEM_DEPS" -eq 1 ]]; then
    echo "[1/6] Skipping system package installation (--skip-system-deps)."
    return
  fi

  local os_id=""
  local os_like=""
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    source /etc/os-release
    os_id="${ID:-}"
    os_like="${ID_LIKE:-}"
  fi

  local distro_family="${os_id} ${os_like}"
  echo "[1/6] Detected OS: ${PRETTY_NAME:-${os_id:-unknown}}"

  local sudo_cmd=""
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    sudo_cmd="sudo"
  fi

  if [[ "$distro_family" == *ubuntu* || "$distro_family" == *debian* ]]; then
    echo "      Installing Ubuntu/Debian dependencies via apt..."
    $sudo_cmd apt-get update
    $sudo_cmd apt-get install -y \
      ffmpeg git curl python3 python3-venv libsndfile1 build-essential
  elif [[ "$distro_family" == *cachyos* || "$distro_family" == *arch* ]]; then
    echo "      Installing CachyOS/Arch dependencies via pacman..."
    $sudo_cmd pacman -S --needed --noconfirm \
      ffmpeg git curl python libsndfile base-devel
  else
    echo "      Warning: Unrecognized distro '${os_id:-unknown}'. Verifying required tools..."
    for tool in ffmpeg git curl; do
      if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Error: '$tool' is required. Please install ffmpeg, git, curl, python3, libsndfile, and build tools."
        exit 1
      fi
    done
  fi
}

install_system_deps

# 2. Install uv (fast Python version + package manager) if missing
if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  echo "[2/6] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
else
  echo "[2/6] uv already installed."
fi
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

# 3. Create Python 3.12 virtual environment (sglang-omni requires Python 3.11-3.12)
echo "[3/6] Setting up Python 3.12 virtual environment at $VENV..."
if [[ ! -d "$VENV" ]]; then
  "$UV_BIN" venv --python 3.12 --seed "$VENV"
fi

echo "      Installing sglang-omni, PyTorch/CUDA, and Web Studio dependencies..."
"$UV_BIN" pip install --python "$VENV/bin/python" \
  sglang-omni huggingface_hub safetensors ninja fastapi uvicorn httpx python-multipart \
  numpy soundfile librosa transformers

# Create CUDA lib64, unversioned .so, and stubs/libcuda.so symlinks for FlashInfer JIT linking
NVCC_PATH="$(find "$VENV"/lib/python*/site-packages/nvidia -maxdepth 3 -name "nvcc" 2>/dev/null | head -n 1 || true)"
if [[ -n "$NVCC_PATH" ]]; then
  CU_DIR="$(dirname "$(dirname "$NVCC_PATH")")"
  if [[ -d "$CU_DIR/lib" ]]; then
    ln -sfn lib "$CU_DIR/lib64"
    (
      cd "$CU_DIR/lib"
      for f in lib*.so.*; do
        [[ -e "$f" ]] || continue
        base="${f%%.so.*}.so"
        [[ -e "$base" ]] || ln -s "$f" "$base"
      done
    )
    HOST_LIBCUDA=""
    for candidate in \
      /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
      /usr/lib/wsl/lib/libcuda.so.1 \
      /usr/lib/libcuda.so.1 \
      /usr/lib64/libcuda.so.1; do
      if [[ -e "$candidate" ]]; then
        HOST_LIBCUDA="$candidate"
        break
      fi
    done
    if [[ -z "$HOST_LIBCUDA" ]] && command -v ldconfig >/dev/null 2>&1; then
      HOST_LIBCUDA="$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 .*x86-64/ {print $NF; exit}' || true)"
    fi
    if [[ -n "$HOST_LIBCUDA" ]]; then
      mkdir -p "$CU_DIR/lib/stubs"
      ln -sfn "$HOST_LIBCUDA" "$CU_DIR/lib/stubs/libcuda.so"
    fi
  fi
fi

# 4. Clean up legacy stock model weights (if upgrading) and download Chiaki native BF16 model
echo "[4/6] Cleaning up any legacy stock model weights & downloading '$SOURCE_REPO'..."
HF_CLI="$VENV/bin/hf"

# Remove older stock weights so upgraders don't waste disk space
for old_path in \
  "$HOME/higgs-audio-v3-tts-4b-fp8" \
  "$HOME/.cache/huggingface/hub/models--bosonai--higgs-audio-v3-tts-4b" \
  "$HOME/.cache/huggingface/hub/models--cloud19--higgs-audio-v3-tts-4b-fp8"; do
  if [[ -e "$old_path" ]]; then
    echo "      Removing old weights: $old_path"
    rm -rf "$old_path"
  fi
done

mkdir -p "$MODELS_DIR"
echo "      Downloading $SOURCE_REPO -> $BF16_DIR ..."
if [[ -n "${HF_TOKEN:-}" ]]; then
  "$HF_CLI" download "$SOURCE_REPO" --local-dir "$BF16_DIR" --token "$HF_TOKEN"
else
  "$HF_CLI" download "$SOURCE_REPO" --local-dir "$BF16_DIR"
fi

# 5. Pre-quantize BF16 -> FP8 on CPU so SGLang-Omni fits comfortably in 8 GB VRAM
echo "[5/6] Pre-quantizing BF16 backbone linear weights to FP8 at $FP8_DIR (CPU-safe)..."
if [[ ! -f "$FP8_DIR/model.safetensors" ]]; then
  "$VENV/bin/python" "$STUDIO_DIR/quantize_fp8.py" \
    --repo "$SOURCE_REPO" \
    --src "$BF16_DIR" \
    --dst "$FP8_DIR"
else
  echo "      FP8 checkpoint already exists at $FP8_DIR, skipping."
fi

# 6. Install desktop app shortcut & CLI command
echo "[6/6] Installing desktop app launcher and 'higgs-studio' command..."
chmod +x "$STUDIO_DIR/setup.sh" "$STUDIO_DIR/install.sh" "$STUDIO_DIR/start.sh" \
  "$STUDIO_DIR/launch-app.sh" "$STUDIO_DIR/stop.sh" "$STUDIO_DIR/quantize_fp8.py"
mkdir -p "$HOME/.local/share/applications" "$HOME/.local/bin"

cat > "$HOME/.local/share/applications/higgs-audio-studio.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Higgs Audio v3 Studio
GenericName=AI Voice & TTS Studio
Comment=Local FP8 Chiaki Higgs Audio v3 TTS & Voice Cloning Studio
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
echo "  Setup Complete!"
echo "========================================================"
echo "  Model (FP8):  $FP8_DIR"
echo "  Launch UI:    $STUDIO_DIR/launch-app.sh"
echo "  Terminal:     $STUDIO_DIR/start.sh"
echo "  Web Studio:   http://localhost:7860"
echo "========================================================"
