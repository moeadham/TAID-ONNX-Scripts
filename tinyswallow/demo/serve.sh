#!/usr/bin/env bash
# Serve the demo locally. WebGPU needs a secure context (localhost is fine).
cd "$(dirname "$0")"
PORT="${1:-8000}"
echo "Open http://localhost:${PORT} in a Chromium-based browser (Chrome/Edge 113+)."
echo "If on a remote box, SSH-tunnel: ssh -L ${PORT}:127.0.0.1:${PORT} <host>"
exec python3 -m http.server "${PORT}"
