#!/usr/bin/env python3
"""Interactive chat with SakanaAI/TAID-LLM-1.5B on the GPU.

Usage:
  ./chat.py                              # interactive REPL (system + user each turn)
  ./chat.py -p "your prompt"             # single shot (uses default system message)
  ./chat.py -s "be terse" -p "hello"     # single shot with explicit system
  ./chat.py --temperature 0.7            # enable sampling

Multi-line input in the REPL: end your message with a single line containing only `EOF`.
"""

from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

DEFAULT_MODEL = "SakanaAI/TAID-LLM-1.5B"


def read_multiline(prompt: str) -> str:
    print(f"{prompt} (single line, or end with `EOF` for multi-line):")
    first = input("> ")
    if first.strip() != "":
        return first
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "EOF":
            break
        lines.append(line)
    return "\n".join(lines)


def build_messages(system: str, user: str) -> list[dict]:
    msgs = []
    if system.strip():
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def generate(model, tokenizer, messages, max_new_tokens, overrides):
    """Generate using the model's own generation_config as defaults.
    `overrides` is a dict of generate() kwargs that override the model defaults."""
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    attn = torch.ones_like(ids)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kw = dict(
        input_ids=ids,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
        # Use the model's generation_config (do_sample=True, temp=0.7, top_p=0.8,
        # top_k=20, rep_penalty=1.1, eos_token_id=[151645,151643]) unless overridden.
        **overrides,
    )

    print("\n--- assistant ---")
    with torch.no_grad():
        out = model.generate(**kw)
    n_new = out.shape[1] - ids.shape[1]
    print(f"\n--- ({n_new} tokens) ---")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-s", "--system", default="", help="System prompt (default: empty → tokenizer's default)")
    ap.add_argument("-p", "--prompt", default=None, help="Single-shot user prompt; if omitted, REPL")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=256)
    ap.add_argument("-t", "--temperature", type=float, default=None,
                    help="Override generation_config.json temperature (default: 0.7 from model)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="Override top_p (default: 0.8 from model)")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Override top_k (default: 20 from model)")
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="Override repetition_penalty (default: 1.1 from model)")
    ap.add_argument("--greedy", action="store_true",
                    help="Force greedy decoding (do_sample=False), ignoring sampling defaults")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    overrides = {}
    if args.greedy:
        overrides["do_sample"] = False
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
        if not args.greedy:
            overrides["do_sample"] = args.temperature > 0
    if args.top_p is not None:
        overrides["top_p"] = args.top_p
    if args.top_k is not None:
        overrides["top_k"] = args.top_k
    if args.repetition_penalty is not None:
        overrides["repetition_penalty"] = args.repetition_penalty

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; running on CPU (will be slow).")
        device = "cpu"
        dtype = torch.float32
    else:
        device = "cuda"
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        print(f"Loading {args.model} on {torch.cuda.get_device_name(0)} (dtype={args.dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map=device,
    )
    model.eval()
    print(f"Loaded. {sum(p.numel() for p in model.parameters())/1e9:.2f}B params; "
          f"GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB" if device == "cuda" else "Loaded.")

    if args.prompt is not None:
        messages = build_messages(args.system, args.prompt)
        generate(model, tokenizer, messages, args.max_new_tokens, overrides)
        return 0

    # REPL
    print("\nInteractive REPL. Press Ctrl-D or type `quit` to exit.\n")
    persistent_system = args.system
    while True:
        try:
            if not persistent_system:
                sys_msg = read_multiline("system")
            else:
                sys_msg = persistent_system
                print(f"system: {sys_msg!r} (reusing; pass empty -s to re-prompt each turn)")
            user_msg = read_multiline("user")
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return 0
        if user_msg.strip().lower() in ("quit", "exit"):
            return 0
        if not user_msg.strip():
            continue
        messages = build_messages(sys_msg, user_msg)
        try:
            generate(model, tokenizer, messages, args.max_new_tokens, overrides)
        except KeyboardInterrupt:
            print("\n(generation interrupted)")
        print()
        # If user did not pre-set --system, ask again next turn
        if not args.system:
            persistent_system = ""


if __name__ == "__main__":
    sys.exit(main())
