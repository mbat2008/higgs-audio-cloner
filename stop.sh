#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${STUDIO_DIR}/studio.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE" || true)"
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
    kill -TERM "$PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

pkill -f "sgl-omni serve.*higgs-audio" 2>/dev/null || true
pkill -f "uvicorn backend:app.*higgs-audio-studio" 2>/dev/null || true

if command -v notify-send >/dev/null 2>&1; then
  notify-send -i "${STUDIO_DIR}/assets/icon.svg" "Higgs Audio v3 Studio" "Servers stopped & GPU VRAM freed." 2>/dev/null || true
fi
echo "Higgs Audio v3 Studio stopped."
