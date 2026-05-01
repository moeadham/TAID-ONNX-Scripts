"""Upload the converted TAID-LLM-1.5B-ONNX folder to HuggingFace."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("upload")

ROOT = Path("/workspace/taid-convert")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default=str(ROOT / "output" / "TAID-LLM-1.5B"))
    p.add_argument("--repo", default="moeadham/TAID-LLM-1.5B-ONNX")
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

    log.info("Uploading folder %s -> %s ...", folder, args.repo)
    info = api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Upload q4 + q4f16 ONNX variants for transformers.js + WebGPU",
    )
    log.info("Upload complete: %s", info)
    log.info("View at: https://huggingface.co/%s", args.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
