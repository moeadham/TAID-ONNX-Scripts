#!/usr/bin/env bash
# Source this file before running anything: `source env.sh`
# Redirects every cache/temp/HF location into /workspace so the small
# 10GB overlay root never fills up.

export ROOT_DIR="/workspace/taid-convert"

export HF_HOME="${ROOT_DIR}/.hf"
export HUGGINGFACE_HUB_CACHE="${ROOT_DIR}/.hf/hub"
export PIP_CACHE_DIR="${ROOT_DIR}/.pip-cache"
export UV_CACHE_DIR="${ROOT_DIR}/.uv-cache"
export TMPDIR="${ROOT_DIR}/.tmp"
export TORCH_HOME="${ROOT_DIR}/.torch"
export XDG_CACHE_HOME="${ROOT_DIR}/.xdg-cache"

mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${TMPDIR}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

# Source a local .env if present (HF_TOKEN, etc.). See .env.example.
if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}"

export VENV="${ROOT_DIR}/.venv"
if [[ -d "${VENV}" ]]; then
  export PATH="${VENV}/bin:${PATH}"
fi
