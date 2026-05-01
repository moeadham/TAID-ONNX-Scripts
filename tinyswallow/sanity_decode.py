"""Run the quantized ONNX model with greedy decoding and decode the actual text.
Compares against the unquantized PyTorch model on the same prompt.

Tests the quantized model on BOTH CPU and CUDA execution providers — CUDA EP is the
closest analog to the WebGPU EP that runs in the browser, so divergence between CPU
and CUDA tells us when the graph has GPU-shader-implementation-specific bugs."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/workspace/taid-convert/tinyswallow/output/TinySwallow-1.5B-Instruct")
ONNX_PATH = ROOT / "onnx" / "model_q4.onnx"

PROMPT = "知識蒸留について簡単に教えてください。"


def run_onnx(n_tokens=24, providers=("CPUExecutionProvider",)):
    tok = AutoTokenizer.from_pretrained(str(ROOT))
    sess = ort.InferenceSession(str(ONNX_PATH), providers=list(providers))
    print(f"[onnx] using providers: {sess.get_providers()}")
    cfg = json.loads((ROOT / "config.json").read_text())
    n_layers = cfg["num_hidden_layers"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]

    msgs = [{"role": "user", "content": PROMPT}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="np")
    print(f"[onnx] prompt ids shape: {ids.shape}")
    print(f"[onnx] decoded prompt:\n{tok.decode(ids[0])}")

    input_ids = ids.astype(np.int64)
    attention_mask = np.ones_like(input_ids)
    position_ids = np.arange(input_ids.shape[1], dtype=np.int64)[None, :]
    feed = {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids}
    for i in range(n_layers):
        feed[f"past_key_values.{i}.key"] = np.zeros((1, n_kv, 0, head_dim), dtype=np.float32)
        feed[f"past_key_values.{i}.value"] = np.zeros((1, n_kv, 0, head_dim), dtype=np.float32)

    eos_set = {cfg["eos_token_id"]} if isinstance(cfg["eos_token_id"], int) else set(cfg["eos_token_id"])
    eos_set.add(151643)  # <|endoftext|>
    eos_set.add(151645)  # <|im_end|>

    generated = []
    out_names = [o.name for o in sess.get_outputs()]
    for step in range(n_tokens):
        outputs = sess.run(None, feed)
        logits = outputs[0]
        next_id = int(logits[0, -1].argmax())
        generated.append(next_id)
        if next_id in eos_set:
            print(f"[onnx] hit eos at step {step}")
            break
        cur_len = int(attention_mask.sum(axis=1)[0])
        attention_mask = np.concatenate([attention_mask, np.ones((1, 1), dtype=np.int64)], axis=1)
        new_past = {}
        for name, val in zip(out_names, outputs):
            if name.startswith("present."):
                _, idx, kind = name.split(".")
                new_past[f"past_key_values.{idx}.{kind}"] = val
        feed = {
            "input_ids": np.array([[next_id]], dtype=np.int64),
            "attention_mask": attention_mask,
            "position_ids": np.array([[cur_len]], dtype=np.int64),
            **new_past,
        }
    text = tok.decode(generated, skip_special_tokens=True)
    print(f"\n[onnx] generated {len(generated)} tokens:\n{text!r}")
    return generated


def run_pt(n_tokens=24):
    tok = AutoTokenizer.from_pretrained("SakanaAI/TinySwallow-1.5B-Instruct")
    m = AutoModelForCausalLM.from_pretrained(
        "SakanaAI/TinySwallow-1.5B-Instruct",
        torch_dtype=torch.bfloat16, device_map="cuda",
    )
    m.eval()
    msgs = [{"role": "user", "content": PROMPT}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    input_ids = enc["input_ids"].to(m.device)
    with torch.no_grad():
        out = m.generate(input_ids, max_new_tokens=n_tokens, do_sample=False)
    new_ids = out[0, input_ids.shape[1]:].cpu().tolist()
    text = tok.decode(new_ids, skip_special_tokens=True)
    print(f"\n[pt-bf16] generated {len(new_ids)} tokens:\n{text!r}")
    return new_ids


if __name__ == "__main__":
    print("=" * 60)
    print("ONNX on CPU EP")
    print("=" * 60)
    cpu_ids = run_onnx(24, providers=["CPUExecutionProvider"])

    print("\n" + "=" * 60)
    print("ONNX on CUDA EP (closest analog to WebGPU EP)")
    print("=" * 60)
    try:
        cuda_ids = run_onnx(24, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    except Exception as e:
        print(f"CUDA EP error: {e}")
        cuda_ids = None

    print("\n" + "=" * 60)
    print("PyTorch (bf16, original)")
    print("=" * 60)
    pt_ids = run_pt(24)

    print()
    print("CPU vs PyTorch match exactly:", cpu_ids[:len(pt_ids)] == pt_ids[:len(cpu_ids)])
    if cuda_ids:
        print("CUDA vs PyTorch match exactly:", cuda_ids[:len(pt_ids)] == pt_ids[:len(cuda_ids)])
        print("CPU vs CUDA match exactly:", cpu_ids == cuda_ids)
