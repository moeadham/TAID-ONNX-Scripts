# TinySwallow-1.5B-Instruct browser demo

Single-file HTML page that loads `moeadham/TinySwallow-1.5B-Instruct-ONNX` (1.06 GB)
via transformers.js v3 + WebGPU. Unlike TAID-LLM-1.5B, this model actually follows
instructions — it's a Sakana AI Japanese-tuned distillation of Qwen2.5-1.5B-Instruct.

## Run

```sh
cd tinyswallow/demo
./serve.sh                # serves on http://localhost:8000
# then open http://localhost:8000 in Chrome/Edge 113+
```

## Notes

- ~1.06 GB download on first run, cached afterwards.
- Defaults to sampling (temperature=0.7) — set temperature to 0 in the UI for greedy decoding.
- System prompt is optional (default is `You are a helpful assistant.`).
- Prompt examples cover both Japanese and English.
- Requires WebGPU enabled in the browser (`chrome://gpu` should show WebGPU available).
