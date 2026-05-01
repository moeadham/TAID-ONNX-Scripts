# TinySwallow ONNX pipeline

Working end-to-end recipe: convert a small instruction-tuned causal-LM HF
checkpoint to 4-bit ONNX, sanity-decode it, push it to HF Hub, and load it in
the browser on real WebGPU.

The defaults target `SakanaAI/TinySwallow-1.5B-Instruct`, but the same recipe
applies to any Qwen2-shaped instruction model under ~2B params — change the
two constants in `convert.py` and re-run.

## End-to-end

Run from the repo root with `source env.sh` already done.

### 1. Configure your token

```sh
cp ../.env.example ../.env
# edit ../.env, paste an HF token with "write" scope
```

### 2. Convert

```sh
python tinyswallow/convert.py
```

Steps inside:
1. `optimum-cli export onnx` → fp32 ONNX
2. `MatMul4BitsQuantizer(block_size=128, is_symmetric=True)` → 4-bit weights for every MatMul
3. Save with `save_as_external_data=True, location="model_q4.onnx_data"` so the graph file stays small and weights stream over Range requests in the browser
4. CPU-side ORT load + a single forward pass to sanity-check no NaN

Output goes to `tinyswallow/output/<OUT_NAME>/`:

```
output/TinySwallow-1.5B-Instruct/
├── config.json, tokenizer*.json, ...
└── onnx/
    ├── model_q4.onnx       (~1 MB graph)
    └── model_q4.onnx_data  (~1.75 GB weights)
```

To convert a different model: edit the two constants near the top of
`convert.py`:

```python
INPUT_REPO = "SakanaAI/TinySwallow-1.5B-Instruct"
OUT_NAME = "TinySwallow-1.5B-Instruct"
```

### 3. Sanity-decode

```sh
python tinyswallow/sanity_decode.py
```

Runs the same prompt through three execution paths and prints whether they
agree token-for-token:

- ONNX on CPU EP
- ONNX on CUDA EP (closest analog to ORT-Web's WebGPU EP — agrees ⇒ browser is likely fine)
- PyTorch bf16 reference

If all three produce coherent output and CPU/CUDA agree, the model is ready
to ship.

### 4. Upload

Edit `upload.py` to point at your repo:

```python
p.add_argument("--repo", default="your-hf-user/TinySwallow-1.5B-Instruct-ONNX")
```

then:

```sh
python tinyswallow/upload.py
```

Reads `HF_TOKEN` from `.env` (sourced by `env.sh`).

### 5. Browser demo

Edit `demo/index.html` line ~53 and set the default model id to your repo:

```html
<input id="model" type="text" value="your-hf-user/your-repo-name" />
```

Then serve:

```sh
tinyswallow/demo/serve.sh    # listens on http://localhost:8000
```

If running on a remote box, SSH-tunnel:

```sh
ssh -L 8000:127.0.0.1:8000 <host>
```

Open http://localhost:8000 in Chrome/Edge 113+. First load downloads the
sidecar (~1.75 GB) into the browser cache; subsequent loads are instant.

## End-to-end browser test (optional)

`test_browser.py` drives a real Chrome via Playwright + CDP under xvfb to
verify WebGPU loads and generates a coherent response — useful if you're
iterating headlessly on a server. Requires:

- A running `tinyswallow/demo/serve.sh`
- `xvfb-run` and `/usr/bin/google-chrome` installed (NOT the playwright-bundled chromium, which SIGTRAPs on some kernels)
- A real GPU exposed to the container with `NVIDIA_DRIVER_CAPABILITIES=compute,display,graphics,utility,video`

```sh
xvfb-run -a python tinyswallow/test_browser.py
```

## File index

| File | What it does |
|---|---|
| `convert.py` | Export → 4-bit quantize → external-data save → CPU sanity. |
| `sanity_decode.py` | Greedy decode on ORT CPU + CUDA + PyTorch bf16; prints token-match. |
| `upload.py` | Push `output/<OUT_NAME>/` to HF Hub; auto-generates a model card. |
| `chat.py` | PyTorch-only interactive chat against the source HF checkpoint (sanity baseline). |
| `test_browser.py` | Playwright + system Chrome + xvfb headless WebGPU end-to-end test. |
| `demo/index.html` | Single-page demo. transformers.js v4.2.0 + WebGPU. |
| `demo/serve.sh` | `python3 -m http.server 8000` wrapper. |

## Notes / gotchas

- **Embeddings stay fp32.** An earlier attempt int8-quantized the embedding
  table to save ~700 MB, but ORT-Web's WebGPU EP doesn't implement Gather on
  int8 tensors, so the model produced garbage. fp16 + a Cast node also broke
  Chrome's WASM allocation cap. Keeping the embedding fp32 in the sidecar is
  correct: the weights stream straight to the GPU buffer and never expand
  in the WASM heap, so embedding size isn't the bottleneck.
- **Pin transformers.js to ≥4.x in the demo.** v3.7.6 has a broken
  `Module.MountedFiles is not available` path for sidecar files. PR #1212
  (in 3.8.0) fixed it; 4.2.0 is what's pinned here.
- **`use_external_data_format: true`** must be passed to
  `AutoModelForCausalLM.from_pretrained` in the demo so transformers.js
  fetches the sidecar.
