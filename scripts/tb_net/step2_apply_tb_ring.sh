#!/bin/bash
# Run from mini01's terminal. --preflight uses read-only SSH and never calls sudo.
set -euo pipefail
cd "$(dirname "$0")"
exec "${MINIMESH_PYTHON:-python3}" -B ring_controller.py "$@"
