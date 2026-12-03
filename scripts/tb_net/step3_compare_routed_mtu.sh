#!/bin/bash
# Run as lab on mini01 in the operator's terminal, starting with the verified jumbo setup.
# The benchmark runs without sudo. Only step2 prompts to change the TB interfaces.
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${MINIMESH_PYTHON:-python3}
apply=./scripts/tb_net/step2_apply_tb_ring.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
[[ -t 0 && $(hostname -s) == mini01 ]] || { echo 'Run from the mini01 terminal.' >&2; exit 2; }
# Keep timed samples from this run separate from earlier/incomplete experiments.
out=$(mktemp -d "${TMPDIR:-/tmp}/minimesh-gate8a-compare.XXXXXXXX")
echo "Measurements: $out"
"$py" -B scripts/tb_net/verify_tb_mesh.py --mtu 9000 --output "$out/initial9000.json"
restore() {
    local result=$?
    trap - EXIT HUP INT TERM
    echo 'Restoring the initial MTU 9000 on the measured TB interfaces.'
    if ! "$apply" --mtu-only --mtu jumbo; then
        echo 'Restore did not finish. Rerun scripts/tb_net/step2_apply_tb_ring.sh --mtu jumbo.' >&2
        exit 1
    fi
    "$py" -B scripts/tb_net/verify_tb_mesh.py --mtu 9000 --output "$out/restored9000.json" || exit 1
    if [[ $result == 0 ]]; then echo "MTU COMPARISON OK: $out"; fi
    exit "$result"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
"$apply" --mtu-only --mtu 1500
"$py" -B scripts/tb_net/verify_tb_mesh.py --mtu 1500 --output "$out/mesh1500.json"
"$py" -B scripts/bench_gate8a_links.py --mtu 1500 --hops 2 3 --output "$out/bench1500-routed.json"
