# TAID-LLM-1.5B browser demo

Single-file HTML page that loads `moeadham/TAID-LLM-1.5B-ONNX` via transformers.js v3 + WebGPU.

## Run

WebGPU requires a secure context, so opening `index.html` directly with `file://` will not work.
Serve it over HTTP instead:

```sh
cd demo
python3 -m http.server 8000
# then open http://localhost:8000 in a Chromium-based browser
```

## Notes

- First load downloads ~1.3 GB (q4f16) or ~1.9 GB (q4) into the browser cache.
- Requires Chrome/Edge 113+ on a desktop with WebGPU enabled. On unsupported devices,
  enable `chrome://flags/#enable-unsafe-webgpu`.
- The dropdown lets you switch between `q4f16` (smaller, faster, fp16 activations — needs fp16 GPU support)
  and `q4` (larger, better numerical fidelity).
- Browser console shows warnings; check there if the model fails to load.
