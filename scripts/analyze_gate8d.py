"""Extract non-overlapping per-rank decode budgets from aligned Gate 8C/8D TP traces."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean


def interval(event):
    return event["ts"], event["ts"] + event["dur"]


def union(intervals, start, stop):
    total = 0
    last = start
    for left, right in sorted(intervals):
        left = max(left, last)
        right = min(right, stop)
        if right > left:
            total += right - left
            last = right
    return total


def analyze(path):
    with gzip.open(path, "rt") as stream:
        doc = json.load(stream)
    events = defaultdict(list)
    for event in doc["traceEvents"]:
        if event["ph"] == "X":
            events[event["pid"]].append(event)
    timestamps = {r: [e["ts"] for e in es] for r, es in events.items()}
    # Rank zero consumes predictions in protocol order, after network delivery.
    feedback = {e["args"]["step"]: interval(e)[1] for e in events[0]
                if e["name"] == "dequantize" and e["args"]["msg_type"] == "PP_LOGITS"}
    steps = sorted(k for k in feedback if 1000 <= k < 10000)
    first_token = feedback[max(k for k in feedback if k >= 10000)]
    previous = first_token
    records = []
    for step in steps:
        end = feedback[step]
        ranks = []
        for rank, es in sorted(events.items()):
            # Include spans starting before the window (notably speculative prefetch).
            # Look back to the previous feedback, spanning at most one earlier round.
            lower = feedback.get(step-2, first_token)
            left = max(0, bisect_left(timestamps[rank], lower) - 1)
            window = es[left:bisect_left(timestamps[rank], end)]
            work = [e for e in window if e["args"].get("step") == step and
                    e["args"].get("op") in ("joint_verify", "pipeline_stage")]
            local = dict(rank=rank, calls=0, rows=None, stage_ms=0, tail_ms=None, post_exchange_ms=None)
            if rank:
                stage, = work
                begin, finish = interval(stage)
                assert previous-2000 <= begin < finish <= end+2000
                active = [(begin, finish)]
                inside = es[bisect_left(timestamps[rank], begin):bisect_left(timestamps[rank], finish)]
                wire = [e for e in inside if e["name"] == "net_send" and e["args"].get("dedicated")]
                full = [e for e in inside if e["args"].get("op") == "tp_reduce"]
                head = [e for e in inside if e["args"].get("op") == "tail_score"]
                assert len(wire) == (44 if rank >= 5 else 42)
                assert not full or len(full) == len(wire)
                assert all(e["args"]["bytes"] == 33 + stage["args"]["rows"] * 10240 for e in wire)
                local.update(calls=len(wire), rows=stage["args"]["rows"], stage_ms=stage["dur"]/1000,
                             tail_ms=head[0]["dur"]/1000 if head else None,
                             post_exchange_ms=(finish-interval(wire[-1])[1])/1000,
                             ar_us=[e["dur"] for e in full], exchange_us=[e["dur"] for e in wire])
            else:
                active = [interval(e) for e in window if e["args"].get("op") in
                          ("draft_propose", "draft_prefetch", "draft_commit")]
                local.update(ar_us=[], exchange_us=[])
            # Assign overlap to model work first, then inter-stage activation wire
            # time, then remaining control/fanout/return traffic and codec work.
            relay = []
            other = []
            for e in window:
                args = e["args"]
                if e["name"] not in ("net_send", "net_recv", "quantize", "dequantize") or args.get("dedicated"):
                    continue
                is_relay = args.get("msg_type") == "PP_ACTIVATION" and {rank, args.get("peer")} in ({2, 3}, {4, 5})
                (relay if is_relay else other).append(interval(e))
            busy = union(active, previous, end)
            plus_relay = union(active + relay, previous, end)
            plus_all = union(active + relay + other, previous, end)
            waits = [interval(e) for e in window if e["args"].get("op") == "gpu_warm_wait"]
            local.update(active_ms=busy/1000, relay_ms=(plus_relay-busy)/1000,
                         other_ms=(plus_all-plus_relay)/1000, residual_ms=(end-previous-plus_all)/1000,
                         warm_wait_ms=union(waits, previous, end)/1000)
            ranks.append(local)
        records.append(dict(step=step, ms=(end-previous)/1000, ranks=ranks))
        previous = end
    return records


def summarize(records):
    summary = []
    for rank in range(7):
        data = [r["ranks"][rank] for r in records]
        d = {key: mean(row[key] for row in data) for key in
             ("stage_ms", "active_ms", "relay_ms", "other_ms", "residual_ms", "warm_wait_ms")}
        for key in ("tail_ms", "post_exchange_ms"):
            d[key] = mean(row[key] for row in data) if data[0][key] is not None else None
        for key in ("ar", "exchange"):
            values = sorted(v for row in data for v in row[key+"_us"])
            d[key+"_ms"] = sum(values)/len(data)/1000 if values else None
            d[key+"_mean_us"] = mean(values) if values else None
            d[key+"_p95_us"] = values[ceil(.95*len(values))-1] if values else None
        summary.append(d)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--step", type=int, help="select a specific protocol step, e.g. 1010")
    args = parser.parse_args()
    rows = [r for trace in args.traces for r in analyze(trace) if args.step is None or r["step"] == args.step]
    print(json.dumps(dict(rounds=len(rows), round_ms=mean(r["ms"] for r in rows), ranks=summarize(rows)), indent=2))
