# TAID ONNX Quantization

Convert small instruction-tuned LLMs to 4-bit ONNX, run them sanity-decode on
CPU/CUDA, push them to HuggingFace, and serve them in the browser via
[transformers.js](https://huggingface.co/docs/transformers.js) + WebGPU.

The repo contains two pipelines:

| Pipeline | Status | Notes |
|---|---|---|
| [`tinyswallow/`](tinyswallow/) | **Working** | `SakanaAI/TinySwallow-1.5B-Instruct` → 4-bit ONNX with external-data sidecar (~1.75 GB), loads on real WebGPU and follows instructions. **Use this as the template for new conversions.** |
| [`taid/`](taid/) | Historical | First attempt with `SakanaAI/TAID-LLM-1.5B`. Quantization is fine, but TAID-LLM is a base model that doesn't follow instructions, so the demo emits incoherent text. Kept for reference. |

## Prerequisites

- Linux (this was developed on Ubuntu 22.04 in a runpod `ai-dock/linux-desktop` container).
- Python 3.10+.
- Optional: NVIDIA GPU with CUDA for the bf16-PyTorch reference + ORT CUDA EP comparison in `sanity_decode.py`.
- Browser-side: Chrome/Edge 113+ with WebGPU enabled.

## Setup

```sh
git clone <your-fork> taid-convert && cd taid-convert
cp .env.example .env       # then edit and paste your HF_TOKEN
python3 -m venv .venv
source env.sh              # picks up .venv, .env, and routes caches into /workspace
pip install -r requirements.txt
```

## Quickstart: convert + publish your own model

See [`tinyswallow/README.md`](tinyswallow/README.md) for the step-by-step.

1. Edit `tinyswallow/convert.py` — set `INPUT_REPO` to the HF model id and `OUT_NAME` to a folder name.
2. `python tinyswallow/convert.py` — produces `tinyswallow/output/<OUT_NAME>/onnx/model_q4.onnx{,_data}`.
3. `python tinyswallow/sanity_decode.py` — verifies CPU EP + CUDA EP + bf16 PyTorch all agree on greedy decode.
4. Edit `tinyswallow/upload.py` — set `--repo` default to `your-hf-user/your-repo-name`.
5. `python tinyswallow/upload.py`.
6. Edit `tinyswallow/demo/index.html` — set the default model id to your HF repo.
7. `tinyswallow/demo/serve.sh` and open http://localhost:8000.

## Repo layout

```
taid-convert/
├── README.md              (this file)
├── env.sh                 (source before running anything)
├── .env.example           (copy to .env, fill HF_TOKEN)
├── requirements.txt
├── tinyswallow/           (working pipeline — TEMPLATE)
│   ├── README.md
│   ├── convert.py         (optimum-cli export → MatMul4BitsQuantizer → external-data sidecar)
│   ├── sanity_decode.py   (CPU EP + CUDA EP + PyTorch bf16 reference, greedy decode)
│   ├── upload.py          (push the output folder to HF Hub)
│   ├── chat.py            (PyTorch CLI chat against the source HF model — sanity check)
│   ├── test_browser.py    (playwright-driven real-WebGPU end-to-end test)
│   └── demo/              (single-page HTML + transformers.js v4 + WebGPU)
└── taid/                  (historical first attempt)
    ├── README.md
    └── ...
```

## Why "external data" matters

The first attempts inlined the 1.76 GB ONNX into a single file. That works in
Python ORT but blows up in transformers.js: ORT-Web parses inline `.onnx` into
the WASM heap, needing roughly 2× the file size as transient memory. Chrome's
WASM heap caps out around 3 GB, so a 1.76 GB inline model crashes with an
allocation error around 3.28 GB.

The fix in `convert.py` is `save_as_external_data=True` with
`location="model_q4.onnx_data"`. The graph file ends up around 1 MB and the
weights live in a sidecar that ORT-Web fetches via Range requests directly
into GPU buffers — never touching the WASM heap. This requires
`@huggingface/transformers@>=3.8.0` (PR #1212) on the demo side; the bundled
demo pins `4.2.0`.
