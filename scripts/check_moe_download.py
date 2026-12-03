"""Read the pinned staging download receipt on mini04 without changing the job."""
import os

import json
import subprocess
import time


def main():
    remote = os.environ.get("MINIMESH_MOE_STATUS_FILE", "$HOME/models/moe_q4_staging.status.json")
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "mini04", "cat", remote],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    state = json.loads(p.stdout)
    age = max(0, time.time() - state["updated"])
    rate = state["bytes_per_s"] if age < 45 and state["status"] == "downloading" else 0
    remaining = state["total"] - state["downloaded"]
    eta = (
        "complete"
        if state["status"] == "verified"
        else (f"{remaining / rate / 60:.1f} min" if rate > 0 else "pending")
    )
    print(
        f"{state['status']}  {state['endpoint']}  {state['revision']}\n"
        f"{state['downloaded']:,} / {state['total']:,} bytes "
        f"({state['downloaded'] / 2**30:.2f} / {state['total'] / 2**30:.2f} GiB), "
        f"{rate / 1e6:.2f} MB/s, ETA {eta}, sample age {age:.0f}s\n"
        f"Pinned sizes/digests verified: {state['verified_files']} / {state['file_count']}; "
        f"SHA-256 recorded: {len(state['sha256'])}"
    )
    if state.get("error"):
        raise SystemExit(state["error"])


if __name__ == "__main__":
    main()
