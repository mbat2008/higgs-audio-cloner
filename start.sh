#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HIGGS_VENV:-$HOME/higgs-venv}"
MODELS_DIR="${HIGGS_MODELS_DIR:-$STUDIO_DIR/models}"
BF16_DIR="${HIGGS_BF16_DIR:-$MODELS_DIR/chiaki-higgs-v3-native}"
FP8_DIR="${HIGGS_FP8_DIR:-$MODELS_DIR/chiaki-higgs-v3-tts-4b-fp8}"
SGLANG_PORT="${SGLANG_PORT:-8000}"
WEB_PORT="${WEB_PORT:-7860}"
USE_CPU=0

for arg in "$@"; do
  if [[ "$arg" == "--cpu" ]]; then
    USE_CPU=1
  fi
done

if [[ ! -d "$VENV" ]]; then
  echo "Error: Virtual environment not found at $VENV. Run ./setup.sh first."
  exit 1
fi

source "$VENV/bin/activate"

# Auto-locate bundled NVIDIA CUDA toolkit inside the venv (if system CUDA_HOME is not set)
if [[ -z "${CUDA_HOME:-}" ]]; then
  FOUND_CUDA="$(find "$VENV"/lib/python*/site-packages/nvidia -maxdepth 3 -name "nvcc" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$FOUND_CUDA" ]]; then
    export CUDA_HOME="$(dirname "$(dirname "$FOUND_CUDA")")"
    export PATH="$CUDA_HOME/bin:$PATH"
  fi
fi

# Self-heal CUDA lib64, unversioned lib*.so, and stubs/libcuda.so symlinks for FlashInfer JIT linking
if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME/lib" ]]; then
  [[ -e "$CUDA_HOME/lib64" ]] || ln -sfn lib "$CUDA_HOME/lib64" 2>/dev/null || true
  if [[ ! -e "$CUDA_HOME/lib/libcudart.so" ]]; then
    (
      cd "$CUDA_HOME/lib"
      for f in lib*.so.*; do
        [[ -e "$f" ]] || continue
        base="${f%%.so.*}.so"
        [[ -e "$base" ]] || ln -s "$f" "$base" 2>/dev/null || true
      done
    )
  fi
  if [[ ! -e "$CUDA_HOME/lib/stubs/libcuda.so" ]]; then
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
      mkdir -p "$CUDA_HOME/lib/stubs" 2>/dev/null || true
      ln -sfn "$HOST_LIBCUDA" "$CUDA_HOME/lib/stubs/libcuda.so" 2>/dev/null || true
    fi
  fi
fi

export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:--DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK}"
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Pick model path (prefer pre-quantized FP8 checkpoint for 8 GB VRAM GPUs)
if [[ -n "${HIGGS_MODEL:-}" ]]; then
  MODEL="$HIGGS_MODEL"
elif [[ -d "$FP8_DIR" && ( -f "$FP8_DIR/model.safetensors" || -f "$FP8_DIR/model.safetensors.index.json" ) ]]; then
  MODEL="$FP8_DIR"
elif [[ -d "$BF16_DIR" && ( -f "$BF16_DIR/model.safetensors" || -f "$BF16_DIR/model.safetensors.index.json" ) ]]; then
  MODEL="$BF16_DIR"
else
  echo "Error: Model weights not found in $FP8_DIR or $BF16_DIR."
  echo "Run ./setup.sh (after authenticating with HF_TOKEN or 'hf auth login') to download and quantize mbat2008/chiaki-higgs-v3-native."
  exit 1
fi

# Auto-detect NVIDIA GPU VRAM (in MiB)
GPU_VRAM_MB=0
if [[ "$USE_CPU" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
fi
if [[ "${GPU_VRAM_MB:-0}" -eq 0 ]]; then
  USE_CPU=1
fi

cleanup() {
  echo ""
  echo "Shutting down servers..."
  [[ -n "${SGLANG_PID:-}" ]] && kill "$SGLANG_PID" 2>/dev/null || true
  [[ -n "${WEB_PID:-}" ]] && kill "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ "$USE_CPU" -eq 1 ]]; then
  echo "[1/2] Starting SGLang-Omni on CPU (4GiB KV cache) on port $SGLANG_PORT..."
  SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
    --model-path "$MODEL" \
    --host 127.0.0.1 \
    --port "$SGLANG_PORT" \
    --allowed-local-media-path "$STUDIO_DIR/voices" \
    --tts_engine.engine.kv_cache_bytes 4GiB &
elif [[ "$GPU_VRAM_MB" -ge 12000 ]]; then
  echo "[1/2] Starting SGLang-Omni on GPU (${GPU_VRAM_MB} MiB VRAM, FP8) on port $SGLANG_PORT..."
  sgl-omni serve \
    --model-path "$MODEL" \
    --host 127.0.0.1 \
    --port "$SGLANG_PORT" \
    --allowed-local-media-path "$STUDIO_DIR/voices" \
    --tts_engine.engine.attention_backend triton \
    --tts_engine.engine.sampling_backend pytorch \
    --tts_engine.engine.quantization fp8 \
    --tts_engine.engine.kv_cache_dtype fp8_e4m3 \
    --tts_engine.engine.mem_fraction_static 0.80 &
else
  echo "[1/2] Starting SGLang-Omni (100% GPU Pre-Quantized FP8 tuned for 8 GB VRAM) on port $SGLANG_PORT..."
  echo "      (Tip: for CPU-only fallback, run: ./start.sh --cpu)"
  sgl-omni serve \
    --model-path "$MODEL" \
    --host 127.0.0.1 \
    --port "$SGLANG_PORT" \
    --allowed-local-media-path "$STUDIO_DIR/voices" \
    --audio_encoder.factory.device cpu \
    --tts_engine.engine.attention_backend triton \
    --tts_engine.engine.sampling_backend pytorch \
    --tts_engine.engine.quantization fp8 \
    --tts_engine.engine.kv_cache_dtype fp8_e4m3 \
    --tts_engine.engine.mem_fraction_static 0.80 \
    --tts_engine.engine.max_running_requests 1 \
    --tts_engine.engine.disable_cuda_graph true \
    --tts_engine.factory.max_new_tokens 800 &
fi
SGLANG_PID=$!

echo "[2/2] Starting Higgs Audio v3 Web Studio on http://localhost:$WEB_PORT ..."
SGLANG_URL="http://127.0.0.1:$SGLANG_PORT" \
HIGGS_MODEL="$MODEL" \
  uvicorn backend:app --app-dir "$STUDIO_DIR" --host 0.0.0.0 --port "$WEB_PORT" &
WEB_PID=$!

echo ""
echo "========================================================"
echo "  Web Studio:   http://localhost:$WEB_PORT"
echo "  SGLang-Omni:  http://localhost:$SGLANG_PORT"
echo "  Press Ctrl+C to stop both servers."
echo "========================================================"

wait
