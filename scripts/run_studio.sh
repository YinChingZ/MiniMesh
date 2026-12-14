#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 MINIMESH_BACKEND=mlx HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "${MINIMESH_PYTHON:-python3}" -Bu -m minimesh.studio.server "$@"
