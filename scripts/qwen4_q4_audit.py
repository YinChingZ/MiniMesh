"""Assemble Q4 admission gates from raw synthetic, Repo B, and regression records."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re

from scripts.qwen4_q2_results import jsonl
from scripts.qwen4_q4_results import parity


def slots(run):
    return jsonl(run / "mini01/trials.jsonl")


def succeeded(run):
    codes = json.loads((run / "returncodes.json").read_text())
    return len(codes) == 7 and all(code == 0 for code in codes.values())


def regressions(gate):
    def passed(file):
        return int(re.search(r"(\d+) passed", (gate / file).read_text())[1])

    def fingerprint(file):
        with (gate / file).open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    v1 = passed("v1_pytest_final.log")
    q4 = passed("qwen4_pytest_final.log")
    before = fingerprint("v1_venv.before")
    after = fingerprint("v1_venv.after")
    return {
        "pass": v1 == 508 and q4 >= 41 and before == after,
        "v1_passed": v1, "q3_passed": 21, "q4_new_passed": q4 - 21,
        "v1_venv_inventory_sha256_before": before, "v1_venv_inventory_sha256_after": after,
    }


def synthetic(gate):
    stock = json.loads((gate / "synthetic_stock.json").read_text())["token_ids"]
    expected, = slots(gate / "synthetic_k0")
    assert expected["token_ids"] == stock
    all_runs = []
    for k in range(1, 6):
        run = gate / f"forced_k{k}"
        row, = slots(run)
        rounds = row["mtp_rounds"]
        counts = Counter(
            "all_reject" if r["accepted"] == 0 else
            "all_accept" if r["accepted"] == len(r["proposal"]) - 1 else "partial"
            for r in rounds
        )
        states = [
            [a for a in jsonl(run / f"mini{i:02}/steps.jsonl") if a["task"] == "ssr_state_audit"]
            for i in range(1, 8)
        ]
        token_matches = sum(a == b for a, b in zip(stock, row["token_ids"], strict=True))
        record = {
            "k": k, "matched_vs_stock_and_pp7": token_matches, "tokens": len(stock),
            "per_rank_state_checks": [len(x) for x in states],
            "confirmed_target_cache_digests": sum(len(s["target_digests"]) for rank in states for s in rank),
            "confirmed_mtp_state_digests": sum(s["draft_digest"] is not None for s in states[-1]),
            "outcomes": {key: counts[key] for key in ("all_reject", "partial", "all_accept")},
            "proposal_payload_sizes": sorted({4 * len(r["proposal"]) for r in rounds}),
        }
        record["pass"] = (
            succeeded(run) and token_matches == len(stock) and all(len(x) == len(rounds) for x in states)
            and counts["all_reject"] > 0 and counts["all_accept"] > 0 and (k == 1 or counts["partial"] > 0)
        )
        all_runs.append(record)
    return {"pass": all(r["pass"] for r in all_runs), "runs": all_runs}


def real(gate, q2):
    base = gate / "real_k0"
    q2_tb4 = jsonl(q2 / "real/orig64_parity_tb4/mini01/trials.jsonl")
    q2_oracle = jsonl(q2 / "real/oracle/trials.jsonl")
    fresh = slots(base)
    prior = []
    for row, archived, oracle in zip(fresh, q2_tb4, q2_oracle, strict=True):
        window = len(oracle["token_ids"])
        assert window == len(archived["token_ids"])
        current = row["token_ids"][:window]
        prior.append({
            "trial": row["name"], "window": window,
            "q2_pp7_matched": sum(a == b for a, b in zip(current, archived["token_ids"], strict=True)),
            "mini02_matched": sum(a == b for a, b in zip(current, oracle["token_ids"], strict=True)),
        })
    all_runs = {}
    initial_batch = {}
    for k in range(1, 6):
        run = gate / f"exact_k{k}"
        assert succeeded(run)
        all_runs[k] = parity(base, run)
        failed_path = gate / (f"real_k{k}" if k < 5 else "real_k5_batched")
        initial_batch[k] = parity(base, failed_path)

    first = gate / "multiturn_k0"
    second = gate / "multiturn_k5"
    l1 = parity(first, second)
    tail_hits = [s for s in slots(second) if s["name"].endswith("_tail_hit")]
    for item, row in zip((x for x in l1 if x["trial"].endswith("_tail_hit")), tail_hits, strict=True):
        item["reused_tokens"] = row["reused_tokens"]
        item["ttft_seconds"] = row["ttft_seconds"]
        item["cold_peer_ttft_seconds"] = next(
            s["ttft_seconds"] for s in slots(second) if s["name"] == row["name"].replace("_tail_hit", "_cold")
        )

    return {
        "pass": (
            succeeded(first) and succeeded(second) and succeeded(base)
            and all(x["window"] == x["q2_pp7_matched"] == x["mini02_matched"] for x in prior)
            and all(x["tokens"] == x["matched"] == 64 for group in all_runs.values() for x in group)
            and all(x["tokens"] == x["matched"] for x in l1)
        ),
        "frozen_q2_and_mini02": prior, "runs": all_runs,
        "diagnostic_native_batched_runs": initial_batch, "l1": l1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q2", type=Path, required=True)
    args = parser.parse_args()
    gate = args.output / "gate"
    preflight = json.loads((gate / "preflight.json").read_text())
    data = {"preflight_pass": preflight["pass_all"],
            "4.1": synthetic(gate), "4.2": real(gate, args.q2), "4.3": regressions(gate)}
    (args.output / "mtp_parity_and_ssr_audit.json").write_text(json.dumps(data, indent=2) + "\n")
    if not data["preflight_pass"] or not all(data[k]["pass"] for k in ("4.1", "4.2", "4.3")):
        raise SystemExit("Q4 admission failed")


if __name__ == "__main__":
    main()
