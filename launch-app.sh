#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB_PORT="${WEB_PORT:-7860}"
URL="http://localhost:${WEB_PORT}"
LOG_FILE="${STUDIO_DIR}/studio.log"
PID_FILE="${STUDIO_DIR}/studio.pid"
APP_PROFILE="${STUDIO_DIR}/.browser-profile"

notify() {
  if command -v notify-send >/dev/null 2>&1; then
    notify-send -i "${STUDIO_DIR}/assets/icon.svg" "Higgs Audio v3 Studio" "$1" 2>/dev/null || true
  fi
}

is_web_up() {
  curl -sf --max-time 1 "http://127.0.0.1:${WEB_PORT}/api/status" >/dev/null 2>&1
}

# 1. Start the backend + SGLang-Omni if not already running
if ! is_web_up; then
  notify "Starting Higgs Audio v3 Studio..."
  nohup "${STUDIO_DIR}/start.sh" "$@" > "${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"

  # Wait up to 25 seconds for the Web Studio UI to come up
  for _ in $(seq 1 50); do
    if is_web_up; then
      break
    fi
    sleep 0.5
  done
fi

# 2. Open in a clean standalone desktop app window (Chromium/Brave --app mode)
for browser in brave brave-browser google-chrome chromium chromium-browser microsoft-edge; do
  if command -v "$browser" >/dev/null 2>&1; then
    exec "$browser" \
      --app="${URL}" \
      --user-data-dir="${APP_PROFILE}" \
      --class="HiggsAudioStudio" \
      --ozone-platform-hint=auto \
      --window-size=1280,860 \
      --no-first-run \
      --no-default-browser-check \
      >/dev/null 2>&1 &
    exit 0
  fi
done

if command -v xdg-open >/dev/null 2>&1; then
  exec xdg-open "${URL}" >/dev/null 2>&1 &
else
  echo "Open ${URL} in your browser."
fi
