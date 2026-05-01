#!/usr/bin/env bash
# Serve the demo locally. WebGPU needs a secure context (http://localhost is treated as secure).
cd "$(dirname "$0")"
PORT="${1:-8000}"
echo "Open http://localhost:${PORT} in a Chromium-based browser (Chrome/Edge 113+)."
exec python3 -m http.server "${PORT}"
