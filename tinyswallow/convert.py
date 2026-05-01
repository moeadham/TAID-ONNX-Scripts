"""Convert SakanaAI/TinySwallow-1.5B-Instruct to ONNX with aggressive quantization
targeting <1GB total size for in-browser transformers.js inference.

Pipeline:
  1. optimum-cli export to fp32 ONNX
  2. Apply MatMul4BitsQuantizer (4-bit symmetric, block_size=32) -- compresses MatMul weights
  3. Replace embed_tokens (~933MB fp32) with int8 + per-row scales -- saves ~700MB
  4. Save inline (no external-data sidecar; transformers.js can't load sidecars)

Output:
  /workspace/taid-convert/tinyswallow/output/TinySwallow-1.5B-Instruct/
    config.json, tokenizer*.json, ...
    onnx/
      model_q4.onnx     (target: ~880MB)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("convert")

ROOT = Path("/workspace/taid-convert")
INPUT_REPO = "SakanaAI/TinySwallow-1.5B-Instruct"
OUT_NAME = "TinySwallow-1.5B-Instruct"


def export_fp32(out_dir: Path) -> None:
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    work = ROOT / ".tmp" / f"export_{INPUT_REPO.replace('/', '_')}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    cmd = [
        "optimum-cli", "export", "onnx",
        "--model", INPUT_REPO,
        "--task", "text-generation-with-past",
        "--framework", "pt",
        "--no-post-process",
        str(work),
    ]
    log.info("running: %s", " ".join(cmd))
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "ORT_NUM_THREADS"):
        env.setdefault(k, "4")
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"optimum-cli exited with code {proc.returncode}")

    # Split: configs to root, ONNX graph + weight blobs to onnx/
    config_suffixes = {".json", ".txt", ".md"}
    for f in sorted(work.iterdir()):
        if not f.is_file():
            continue
        if f.suffix.lower() in config_suffixes:
            shutil.move(str(f), out_dir / f.name)
        else:
            shutil.move(str(f), onnx_dir / f.name)

    consolidate_external_data(onnx_dir / "model.onnx")
    try:
        work.rmdir()
    except OSError:
        pass


def consolidate_external_data(model_path: Path) -> None:
    """Re-save with a single .onnx_data sidecar so we can load with one file ref."""
    log.info("consolidating external data...")
    parent = model_path.parent
    sidecar_name = model_path.stem + ".onnx_data"
    m = onnx.load(str(model_path), load_external_data=True)
    pre = {p.name for p in parent.iterdir() if p.is_file()}
    onnx.save(
        m, str(model_path),
        save_as_external_data=True, all_tensors_to_one_file=True,
        location=sidecar_name, size_threshold=1024, convert_attribute=False,
    )
    keep = {model_path.name, sidecar_name}
    for n in pre:
        if n in keep:
            continue
        f = parent / n
        if f.suffix in ("", ".weight", ".bias") or "MatMul" in f.name or f.name.startswith("model."):
            try:
                f.unlink()
            except OSError:
                pass


def quantize_matmul_q4(onnx_dir: Path) -> onnx.ModelProto:
    log.info("loading consolidated fp32 model for q4 quantize...")
    m = onnx.load(str(onnx_dir / "model.onnx"))
    log.info("MatMul4BitsQuantizer (block_size=128, symmetric)...")
    q = MatMul4BitsQuantizer(m, block_size=128, is_symmetric=True)
    q.process()
    return q.model.model


def quantize_embed_int8_per_row(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert the largest fp32 initializer (embed_tokens, ~933 MB) to fp16 and
    Cast it back to fp32 after Gather.

    NOTE: An earlier int8-per-row variant was tried but produced garbage in
    transformers.js + WebGPU because ORT-Web's WebGPU EP doesn't support
    Gather on int8 tensors. fp16 Gather IS supported, so we use that instead.

    Graph rewrite:
      Gather(embed_fp16, ids)         -> selected_fp16 (B, T, H)
      Cast(fp16 -> float)             -> orig_out fp32
    """
    graph = model.graph

    # Locate the embedding table by size
    embed_init = None
    embed_size = 0
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.nbytes > embed_size:
                embed_size = arr.nbytes
                embed_init = init
                embed_arr = arr
    if embed_init is None:
        raise RuntimeError("no fp32 initializer found")
    embed_name = embed_init.name
    log.info("embed table: %s shape=%s (%.1f MB)",
             embed_name, embed_arr.shape, embed_size / 1e6)

    # fp32 -> fp16
    embed_fp16 = embed_arr.astype(np.float16)
    log.info("  fp16 embed: %.1f MB (was %.1f MB)",
             embed_fp16.nbytes / 1e6, embed_size / 1e6)
    new = numpy_helper.from_array(embed_fp16, embed_name)
    embed_init.CopyFrom(new)

    # Find the Gather and append a Cast(fp16->fp32) right after it
    target = None
    for n in graph.node:
        if n.op_type == "Gather" and embed_name in n.input:
            target = n
            break
    if target is None:
        raise RuntimeError(f"no Gather consumes {embed_name}")
    log.info("  inserting Cast after Gather %s", target.name)

    orig_out = target.output[0]
    fp16_out = orig_out + "_fp16"
    target.output[0] = fp16_out

    cast_node = helper.make_node(
        "Cast", inputs=[fp16_out], outputs=[orig_out],
        name=target.name + "_cast_fp16_to_fp32", to=TensorProto.FLOAT,
    )
    idx = list(graph.node).index(target)
    graph.node.insert(idx + 1, cast_node)
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-q4", action="store_true",
                    help="if set, just embed-quant the existing q4 model file")
    args = ap.parse_args()

    out_dir = ROOT / "tinyswallow" / "output" / OUT_NAME
    onnx_dir = out_dir / "onnx"

    if not args.skip_export:
        log.info("=== Step 1/3: optimum-cli ONNX export ===")
        export_fp32(out_dir)
    else:
        log.info("--skip-export: reusing %s", onnx_dir / "model.onnx")

    if not args.skip_q4:
        log.info("=== Step 2/3: quantize MatMul to 4-bit ===")
        m = quantize_matmul_q4(onnx_dir)
    else:
        log.info("loading existing model_q4.onnx for embed step...")
        m = onnx.load(str(onnx_dir / "model_q4.onnx"))

    # Step 3 (custom embed rewrite) intentionally skipped:
    # - int8 Gather → ORT-Web WebGPU EP doesn't support that op signature (got garbage output)
    # - fp16 embed + Cast → still made model 1.29 GB inline → 2× WASM heap blows past Chrome's allocation cap
    # The proper fix is sidecar external data so weights stream straight into the GPU buffer
    # and never touch the WASM heap. Embed stays fp32 in the sidecar; that's fine for browser memory.
    log.info("=== Step 3/3: skipped (no embed rewrite; weights go to sidecar) ===")

    log.info("saving final model with external-data sidecar (model_q4.onnx + model_q4.onnx_data)...")
    final = onnx_dir / "model_q4.onnx"
    sidecar_name = "model_q4.onnx_data"
    onnx.save(
        m, str(final),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=sidecar_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    graph_sz = os.path.getsize(final)
    sidecar_sz = os.path.getsize(onnx_dir / sidecar_name)
    log.info("  graph: model_q4.onnx %.2f MB", graph_sz / 1e6)
    log.info("  weights: %s %.2f MB", sidecar_name, sidecar_sz / 1e6)

    # Cleanup the fp32 base files we consolidated earlier (model.onnx + model.onnx_data)
    for f in ("model.onnx", "model.onnx_data"):
        p = onnx_dir / f
        if p.exists() and p.name not in ("model_q4.onnx", sidecar_name):
            p.unlink()
            log.info("removed %s", f)

    log.info("verifying model_q4.onnx with ORT...")
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    log.info("  LOAD OK (%d inputs, %d outputs)",
             len(sess.get_inputs()), len(sess.get_outputs()))

    # Sanity-check single forward pass
    cfg = json.loads((out_dir / "config.json").read_text())
    n_layers = cfg["num_hidden_layers"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    ids = np.array([[151644, 8948, 198, 2610]], dtype=np.int64)
    feed = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "position_ids": np.arange(ids.shape[1], dtype=np.int64)[None, :],
    }
    for i in range(n_layers):
        feed[f"past_key_values.{i}.key"] = np.zeros((1, n_kv, 0, head_dim), dtype=np.float32)
        feed[f"past_key_values.{i}.value"] = np.zeros((1, n_kv, 0, head_dim), dtype=np.float32)
    logits = sess.run(["logits"], feed)[0]
    assert not np.isnan(logits).any(), "logits contain NaN!"
    log.info("  logits shape=%s, no NaN, argmax_last=%d",
             logits.shape, int(logits[0, -1].argmax()))

    log.info("Final upload payload:")
    total = 0
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            total += p.stat().st_size
            log.info("  %-30s  %8.2f MB", str(p.relative_to(out_dir)), p.stat().st_size / 1e6)
    log.info("Total: %.2f MB", total / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
