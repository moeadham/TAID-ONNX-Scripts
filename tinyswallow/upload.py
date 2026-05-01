#!/usr/bin/env python3
"""Upload the TinySwallow ONNX folder to HuggingFace."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("upload")

ROOT = Path("/workspace/taid-convert/tinyswallow")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default=str(ROOT / "output" / "TinySwallow-1.5B-Instruct"))
    p.add_argument("--repo", default="moeadham/TinySwallow-1.5B-Instruct-ONNX")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        log.error("Folder %s does not exist", folder)
        return 1

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        log.error("HF_TOKEN is not set")
        return 1

    api = HfApi(token=token)
    log.info("Creating repo %s (private=%s)...", args.repo, args.private)
    api.create_repo(repo_id=args.repo, exist_ok=True, private=args.private, repo_type="model")

    # Write a minimal README pointing at the original.
    readme = (folder / "README.md")
    if not readme.exists():
        readme.write_text(f"""---
library_name: transformers.js
base_model:
- SakanaAI/TinySwallow-1.5B-Instruct
pipeline_tag: text-generation
license: apache-2.0
tags:
- onnx
- webgpu
- qwen2
- transformers.js
---

# TinySwallow-1.5B-Instruct (ONNX, q4 + int8 embed)

ONNX-quantized version of [SakanaAI/TinySwallow-1.5B-Instruct](https://huggingface.co/SakanaAI/TinySwallow-1.5B-Instruct)
for in-browser inference with [transformers.js](https://huggingface.co/docs/transformers.js) v3 + WebGPU.

## File

| File | Size | Notes |
|------|------|-------|
| `onnx/model_q4.onnx` | ~1.06 GB | 4-bit MatMul (block_size=128, sym) + int8 per-row embeddings; everything inline. |

## Usage

```js
import {{ pipeline }} from "@huggingface/transformers";

const generator = await pipeline(
  "text-generation",
  "{args.repo}",
  {{ device: "webgpu", dtype: "q4" }}
);
const out = await generator(
  [{{ role: "user", content: "知識蒸留について簡単に教えてください。" }}],
  {{ max_new_tokens: 256 }}
);
console.log(out[0].generated_text);
```
""", encoding="utf-8")
        log.info("Wrote README.md")

    log.info("Uploading folder %s -> %s ...", folder, args.repo)
    info = api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Upload q4 + int8-embed ONNX for transformers.js + WebGPU",
    )
    log.info("Upload complete: %s", info)
    log.info("View at: https://huggingface.co/%s", args.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
