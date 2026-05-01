"""Export SakanaAI/TAID-LLM-1.5B to ONNX, quantize to q4 + q4f16, prepare upload payload.

Output layout (matches transformers.js convention):
    output/TAID-LLM-1.5B/
        config.json, tokenizer*.json, generation_config.json, ...
        onnx/
            model_q4.onnx
            model_q4f16.onnx
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
from onnxconverter_common import float16 as onnx_float16
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("convert")

ROOT = Path("/workspace/taid-convert")
DEFAULT_INPUT = "SakanaAI/TAID-LLM-1.5B"
DEFAULT_OUTNAME = "TAID-LLM-1.5B"


def export_fp32(input_model_id: str, out_dir: Path) -> None:
    """Run optimum-cli to export the model as fp32 ONNX, then split into onnx/ + root.

    optimum-cli emits per-tensor external-data files (no consolidated `model.onnx_data`),
    so we move EVERY non-config file into onnx/, then re-save the model with
    all_tensors_to_one_file=True to consolidate into model.onnx + model.onnx_data.

    Container constraints we must respect: 32GB memory cap, 8 CPUs (despite /proc showing 192),
    so we cap thread counts and skip optimum's validation step (which OOMs by running the model).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(exist_ok=True)

    # Use a non-temp directory so we can resume if something fails partway.
    work_dir = ROOT / ".tmp" / f"export_{input_model_id.replace('/', '_')}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    cmd = [
        "optimum-cli", "export", "onnx",
        "--model", input_model_id,
        "--task", "text-generation-with-past",
        "--framework", "pt",
        "--no-post-process",  # skip the post-export model-merging step
        str(work_dir),
    ]
    log.info("Running: %s", " ".join(cmd))
    env = os.environ.copy()
    # Cap thread counts: optimum's validation step otherwise spawns 192 threads
    # and the cgroup affinity mask explodes; also keeps memory bounded.
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env.setdefault("NUMEXPR_NUM_THREADS", "4")
    env.setdefault("ORT_NUM_THREADS", "4")
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"optimum-cli exited with code {proc.returncode}. "
            f"Working dir preserved at {work_dir} for debugging."
        )

    log.info("Splitting outputs: configs → root, ONNX graph + external data → onnx/")
    config_suffixes = {".json", ".txt", ".md"}
    for f in sorted(work_dir.iterdir()):
        if not f.is_file():
            continue
        if f.suffix.lower() in config_suffixes:
            log.info("  config: %s -> %s", f.name, out_dir / f.name)
            shutil.move(str(f), out_dir / f.name)
        else:
            # ONNX graph (model.onnx) + every external-data tensor file
            shutil.move(str(f), onnx_dir / f.name)

    consolidate_external_data(onnx_dir / "model.onnx")

    # Cleanup the (now-empty) work dir
    try:
        work_dir.rmdir()
    except OSError:
        log.info("work_dir not empty after move (leftover dirs ok), leaving it")

    log.info("Export complete. Contents of %s:", out_dir)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            log.info("  %s  %.2f MB", p.relative_to(out_dir), sz / 1e6)


def consolidate_external_data(model_path: Path) -> None:
    """Re-save an ONNX model with all_tensors_to_one_file=True so external data
    lives in a single sidecar `model.onnx_data` instead of hundreds of per-tensor files.
    """
    log.info("Consolidating external data for %s ...", model_path)
    parent = model_path.parent
    sidecar_name = model_path.stem + ".onnx_data"
    # Load with external data resolved against parent dir
    model = onnx.load(str(model_path), load_external_data=True)
    # Note all the per-tensor files that existed before; we'll delete them after save
    pre_save_files = {p.name for p in parent.iterdir() if p.is_file()}
    # Save consolidated
    onnx.save(
        model,
        str(model_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=sidecar_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    # Remove the old per-tensor blobs (anything that's not the new model.onnx or model.onnx_data)
    keep = {model_path.name, sidecar_name}
    for name in pre_save_files:
        if name in keep:
            continue
        # Only remove files that look like external-data tensor blobs (no extension or .weight/.bias suffix)
        f = parent / name
        if f.suffix in ("", ".weight", ".bias") or f.suffix == "" or "MatMul" in f.name or f.name.startswith("model."):
            try:
                f.unlink()
                log.debug("removed leftover %s", f.name)
            except OSError:
                pass
    log.info("Consolidated. %s = %.2f MB, %s = %.2f MB",
             model_path.name, model_path.stat().st_size / 1e6,
             sidecar_name, (parent / sidecar_name).stat().st_size / 1e6)


def quantize_q4(onnx_dir: Path) -> None:
    """Apply q4 (MatMulNBits, 4-bit symmetric) and q4f16 (q4 → fp16) variants.

    The base fp32 model is loaded with external_data so we don't OOM. After this,
    onnx_dir contains model.onnx[+_data], model_q4.onnx, model_q4f16.onnx.
    """
    base_files = sorted([
        p for p in onnx_dir.glob("*.onnx")
        if not any(p.stem.endswith(s) for s in ("_q4", "_q4f16", "_fp16", "_int8", "_uint8", "_quantized", "_bnb4"))
    ])
    if not base_files:
        raise RuntimeError(f"No base ONNX file in {onnx_dir}")

    for base_file in base_files:
        stem = base_file.stem
        log.info("Loading base model %s for quantization...", base_file.name)
        # load_external_data=True (default) reads model.onnx_data alongside
        model = onnx.load(str(base_file))

        log.info("Quantizing %s -> %s_q4.onnx (4-bit symmetric, block_size=32)...", stem, stem)
        q4_quantizer = MatMul4BitsQuantizer(model, block_size=32, is_symmetric=True)
        q4_quantizer.process()
        q4_model = q4_quantizer.model.model
        q4_path = onnx_dir / f"{stem}_q4.onnx"
        # Save with external data threshold so weights >1KB go into a side file when needed.
        # For ~1GB models we likely fit in a single file, but keep external-data option just in case.
        onnx.save(
            q4_model,
            str(q4_path),
            save_as_external_data=False,
        )
        log.info("Wrote %s (%.2f MB)", q4_path.name, q4_path.stat().st_size / 1e6)

        log.info("Converting %s_q4 -> %s_q4f16 (fp16 for non-quantized tensors)...", stem, stem)
        q4f16_model = onnx_float16.convert_float_to_float16(q4_model, keep_io_types=True)
        q4f16_path = onnx_dir / f"{stem}_q4f16.onnx"
        onnx.save(q4f16_model, str(q4f16_path), save_as_external_data=False)
        log.info("Wrote %s (%.2f MB)", q4f16_path.name, q4f16_path.stat().st_size / 1e6)

        del model, q4_quantizer, q4_model, q4f16_model
        gc.collect()


def trim_fp32(onnx_dir: Path) -> None:
    """Delete the fp32 base files (model.onnx + model.onnx_data) to keep the upload near 1.5GB."""
    for f in onnx_dir.iterdir():
        if not f.is_file():
            continue
        stem = f.stem
        suf = f.suffix
        if suf in (".onnx", ".onnx_data") and not any(stem.endswith(s) for s in ("_q4", "_q4f16")):
            log.info("Removing fp32 base file: %s (%.2f MB)", f.name, f.stat().st_size / 1e6)
            f.unlink()


def write_readme(out_dir: Path, input_model_id: str, output_repo: str) -> None:
    name = input_model_id.split("/")[-1]
    readme = f"""---
library_name: transformers.js
base_model:
- {input_model_id}
pipeline_tag: text-generation
license: apache-2.0
tags:
- onnx
- webgpu
- qwen2
- transformers.js
---

# {name} (ONNX, q4/q4f16 for transformers.js + WebGPU)

This is an ONNX-quantized version of [{input_model_id}](https://huggingface.co/{input_model_id})
intended for in-browser inference with [transformers.js](https://huggingface.co/docs/transformers.js)
v3 + WebGPU.

## Variants

| File | Size (approx) | Notes |
|------|--------------|-------|
| `onnx/model_q4.onnx`    | ~1 GB    | 4-bit symmetric MatMulNBits, block size 32. Closest match to GGUF Q4_K_M. |
| `onnx/model_q4f16.onnx` | ~0.8 GB  | q4 weights + fp16 activations. Smaller and faster on WebGPU. |

## Usage

```js
import {{ pipeline }} from "@huggingface/transformers";

const generator = await pipeline(
  "text-generation",
  "{output_repo}",
  {{ device: "webgpu", dtype: "q4f16" }}
);

const messages = [{{ role: "user", content: "Respond with pong" }}];
const output = await generator(messages, {{ max_new_tokens: 32 }});
console.log(output[0].generated_text);
```

## Provenance

- Base model: `{input_model_id}` (Qwen2-1.5B-Instruct distilled by SakanaAI via TAID).
- Exported with `optimum-cli export onnx --task text-generation-with-past`.
- Quantized with `onnxruntime.quantization.matmul_nbits_quantizer.MatMulNBitsQuantizer`
  (bits=4, block_size=32, symmetric) and `onnxconverter_common.float16` for the q4f16 variant.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    log.info("Wrote README.md")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=DEFAULT_INPUT, help="HF model id to convert")
    p.add_argument("--out-name", default=DEFAULT_OUTNAME, help="Local folder name under output/")
    p.add_argument("--output-repo", default="moeadham/TAID-LLM-1.5B-ONNX",
                   help="Target HF repo (used in README usage snippet)")
    p.add_argument("--skip-export", action="store_true",
                   help="Reuse existing fp32 export in out_dir/onnx instead of re-running optimum-cli")
    p.add_argument("--skip-quantize", action="store_true")
    args = p.parse_args()

    out_dir = ROOT / "output" / args.out_name
    onnx_dir = out_dir / "onnx"

    if not args.skip_export:
        log.info("=== Step 1/3: optimum-cli ONNX export ===")
        export_fp32(args.input, out_dir)
    else:
        log.info("--skip-export: reusing existing %s", onnx_dir)

    if not args.skip_quantize:
        log.info("=== Step 2/3: quantize (q4 + q4f16) ===")
        quantize_q4(onnx_dir)

    log.info("=== Step 3/3: trim fp32 base + write README ===")
    trim_fp32(onnx_dir)
    write_readme(out_dir, args.input, args.output_repo)

    log.info("Final upload payload at %s:", out_dir)
    total = 0
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total += sz
            log.info("  %-40s  %8.2f MB", str(p.relative_to(out_dir)), sz / 1e6)
    log.info("Total payload: %.2f MB", total / 1e6)

    return 0


if __name__ == "__main__":
    sys.exit(main())
