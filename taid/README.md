# TAID-LLM-1.5B (historical)

This was the first attempt — converting `SakanaAI/TAID-LLM-1.5B` to 4-bit ONNX
for in-browser inference.

**Use [`../tinyswallow/`](../tinyswallow/) for new conversions.** That pipeline
is structured the same way and actually produces coherent output.

## Why this didn't ship

The quantization works fine — the resulting ONNX runs on CPU EP and CUDA EP and
matches the PyTorch reference token-for-token. The problem is upstream:
TAID-LLM-1.5B is a base model, not an instruction-tuned model. It doesn't
follow chat templates and rambles instead of answering "Respond with pong".
For a browser demo that's a dealbreaker.

`SakanaAI/TinySwallow-1.5B-Instruct` (a Qwen2.5-1.5B-Instruct distillation by
Sakana AI for Japanese) is the same architecture, same size, but actually
follows instructions, so we switched to that.

## What's here

| File | What it does |
|---|---|
| `convert.py` | Same export + 4-bit quantize + sidecar save as the working pipeline. |
| `sanity_check.py` | CPU/CUDA/PyTorch greedy-decode comparison (the model output is incoherent in all three — that's the bug, but it's *consistently* incoherent). |
| `taid.py`, `chat.py` | PyTorch-only loaders for poking at the original HF model. |
| `upload.py` | Pushes `output_TAID-LLM-1.5B/` to HF Hub. |
| `demo/` | Single-page browser demo, identical structure to `tinyswallow/demo/`. |

The HF repo `moeadham/TAID-LLM-1.5B-ONNX` was published from this code as a
working transformers.js + WebGPU artifact — it loads and runs, it just doesn't
say anything useful.
