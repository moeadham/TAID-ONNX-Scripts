"""Quick sanity check: load model_q4.onnx via onnxruntime + transformers tokenizer,
run greedy decoding on the prompt 'Respond with pong', print output.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sanity")

ROOT = Path("/workspace/taid-convert")
MODEL_DIR = ROOT / "output" / "TAID-LLM-1.5B"
ONNX_PATH = MODEL_DIR / "onnx" / "model_q4.onnx"


def main() -> int:
    if not ONNX_PATH.exists():
        log.error("Missing %s", ONNX_PATH)
        return 1

    log.info("Loading tokenizer from %s", MODEL_DIR)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    log.info("Loading ONNX session from %s (%.0f MB)",
             ONNX_PATH, ONNX_PATH.stat().st_size / 1e6)
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    log.info("Inputs: %s", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
    log.info("Outputs: %s", [(o.name, o.shape) for o in sess.get_outputs()])

    messages = [{"role": "user", "content": "Respond with pong"}]
    prompt_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="np")
    log.info("Prompt token ids shape: %s", prompt_ids.shape)
    log.info("Decoded prompt:\n%s", tok.decode(prompt_ids[0], skip_special_tokens=False))

    # Build initial inputs. Model expects input_ids, attention_mask, position_ids,
    # plus past_key_values.{i}.{key,value} for each layer.
    config_path = MODEL_DIR / "config.json"
    import json
    cfg = json.loads(config_path.read_text())
    n_layers = cfg["num_hidden_layers"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]

    seq_len = prompt_ids.shape[1]
    input_ids = prompt_ids.astype(np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)
    position_ids = np.arange(seq_len, dtype=np.int64)[None, :]

    # Empty past KV cache (shape: [batch, n_kv_heads, 0, head_dim])
    past_kv = {}
    for i in range(n_layers):
        empty = np.zeros((1, n_kv_heads, 0, head_dim), dtype=np.float32)
        past_kv[f"past_key_values.{i}.key"] = empty
        past_kv[f"past_key_values.{i}.value"] = empty

    feed = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        **past_kv,
    }

    # Greedy decode N tokens
    eos_ids = {cfg.get("eos_token_id", 151645), 151643, 151645}
    if isinstance(cfg.get("eos_token_id"), list):
        eos_ids.update(cfg["eos_token_id"])

    generated = []
    max_new = 32
    for step in range(max_new):
        outputs = sess.run(None, feed)
        # The first output is logits (B, T, V); subsequent are present.{i}.{key,value}
        logits = outputs[0]
        next_id = int(logits[0, -1].argmax())
        generated.append(next_id)
        if next_id in eos_ids:
            log.info("Hit EOS at step %d", step)
            break

        # Update inputs for next step (single-token continuation, growing kv cache)
        cur_len = int(attention_mask.sum(axis=1)[0])
        attention_mask = np.concatenate(
            [attention_mask, np.ones((1, 1), dtype=np.int64)], axis=1
        )
        input_ids = np.array([[next_id]], dtype=np.int64)
        position_ids = np.array([[cur_len]], dtype=np.int64)

        # Move present kv into past kv slots
        new_past = {}
        out_names = [o.name for o in sess.get_outputs()]
        for name, val in zip(out_names, outputs):
            if name.startswith("present."):
                _, idx, kind = name.split(".")
                new_past[f"past_key_values.{idx}.{kind}"] = val

        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            **new_past,
        }

    text = tok.decode(generated, skip_special_tokens=True)
    log.info("Generated %d tokens", len(generated))
    log.info("=== OUTPUT ===\n%s\n==============", text)

    if len(text.strip()) == 0:
        log.error("Generated empty string — model may be broken")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
