#!/usr/bin/env python3
"""Chat with SakanaAI/TinySwallow-1.5B-Instruct on the GPU.

Usage:
  ./tinyswallow.py                                    # interactive REPL
  ./tinyswallow.py -p "知識蒸留について簡単に教えてください。"
  ./tinyswallow.py -s "Be concise." -p "Hello"
"""

from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

REPO = "SakanaAI/TinySwallow-1.5B-Instruct"


def build_messages(system: str, user: str) -> list[dict]:
    msgs = []
    if system.strip():
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def generate(model, tokenizer, messages, max_new_tokens):
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print("\n--- assistant ---")
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            streamer=streamer,
        )
    n_new = output_ids.shape[1] - input_ids.shape[1]
    print(f"\n--- ({n_new} tokens) ---")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--system", default="")
    ap.add_argument("-p", "--prompt", default=None)
    ap.add_argument("-n", "--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device == "cpu":
        print("WARNING: no CUDA — running on CPU (slow).")
        dtype = torch.float32

    print(f"Loading {REPO} on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'} (dtype={args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=dtype, device_map=device)
    model.eval()
    if device == "cuda":
        print(f"Loaded. GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    else:
        print("Loaded.")

    if args.prompt is not None:
        generate(model, tokenizer, build_messages(args.system, args.prompt), args.max_new_tokens)
        return 0

    print("\nInteractive REPL. Ctrl-D or `quit` to exit.\n")
    while True:
        try:
            sys_msg = args.system or input("system> ").strip()
            user_msg = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return 0
        if user_msg.lower() in ("quit", "exit"):
            return 0
        if not user_msg:
            continue
        try:
            generate(model, tokenizer, build_messages(sys_msg, user_msg), args.max_new_tokens)
        except KeyboardInterrupt:
            print("\n(interrupted)")
        print()


if __name__ == "__main__":
    sys.exit(main())
