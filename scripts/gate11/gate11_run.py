"""Checkpoint physical Gate 11 trials. Each launcher session rebuilds the KV cache."""
import concurrent.futures
from contextlib import ExitStack
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean, median, quantiles, stdev
import subprocess
import sys
import time

from minimesh.runtime.launcher import run_case
from scripts.analyze_gate9 import parity, window
from scripts.run_gate3_cluster import CASEBOOK, MODELS, ROOT, TASK, load_tokenizer
from scripts.run_gate10 import disk_free, read, save

SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(os.environ.get("MINIMESH_GATE11_WORK", SCRIPT_DIR)).resolve()
RAW = WORK / "gate11_raw"
NODES = [f"mini{i:02}" for i in range(1, 8)]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
PYTHON = sys.executable
ORIG = read(ROOT / "docs/GATE5_MEASUREMENTS.json")["models"]["q8"]["prompt_ids"]
Q8_REF = read(ROOT / "docs/GATE6_MEASUREMENTS.json")["runs"]["q8_pp7"][0]["generated_ids"]
MOE_REF = next(r for r in read(ROOT / "docs/gate9_multiprompt_results.json")["runs"]
               if (r["model"], r["mode"], r["prompt"]) == ("moe", "pp", "orig128"))["ranks"][0]["generated_token_ids"][:64]
T95 = {2: 12.7062047364, 3: 4.30265272975, 4: 3.18244630528, 5: 2.7764451052, 10: 2.26215716285}
CONFIGS = [
    ("q8", "pp", "off"), ("q8", "tp", "off"), ("q8", "tp", "decode_only"),
    ("q8", "k4", "off"), ("q8", "k4", "decode_only"), ("q8", "k5", "decode_only"),
    ("moe", "pp", "off"), ("moe", "k3", "off"), ("moe", "adaptive", "off"),
]


def summary(values):
    n = len(values)
    result = {"n": n, "mean": mean(values), "median": median(values),
              "min": min(values), "max": max(values)}
    if n > 1:
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        sd = stdev(values)
        half = T95[n] * sd / n**.5 if n in T95 else None
        result.update(sample_sd=sd, q1=q1, q3=q3, iqr=q3-q1,
                      ci95=[result["mean"]-half, result["mean"]+half] if half is not None else None)
    return result


def clocks(node):
    if node == NODES[0]:
        return {"offset_s": 0, "rtt_s": 0}
    values = []
    # A persistent interpreter gives a round trip independent of SSH setup time.
    remote = "import sys,time; [(print(time.time(),flush=True)) for line in sys.stdin]"
    cmd = SSH + [node, f"{PYTHON} -u -c '{remote}'"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for _ in range(12):
            t0 = time.time()
            proc.stdin.write("\n")
            proc.stdin.flush()
            stamp = float(proc.stdout.readline())
            t1 = time.time()
            values.append((t1-t0, stamp-(t0+t1)/2))
        proc.stdin.close()
        proc.wait(timeout=5)
    rtt, offset = min(values)
    return {"offset_s": offset, "rtt_s": rtt}


def macmon_path(node):
    cmd = 'for bin in "${MINIMESH_MACMON_BIN:-}" "$(command -v macmon 2>/dev/null || true)" /opt/homebrew/bin/macmon /usr/local/bin/macmon; do if test -n "$bin" && test -x "$bin"; then echo "$bin"; exit; fi; done; exit 1'
    return subprocess.check_output(SSH + [node, cmd], text=True, timeout=10).strip()


class Telemetry:
    def __init__(self, stem, nodes=NODES, interval=500):
        self.stem, self.nodes, self.interval = stem, nodes, interval
        self.processes = {}
        self.files = {}

    def start(self, stack):
        with concurrent.futures.ThreadPoolExecutor() as pool:
            self.clock = dict(zip(self.nodes, pool.map(clocks, self.nodes), strict=True))
            self.bin = dict(zip(self.nodes, pool.map(macmon_path, self.nodes), strict=True))
        for node in self.nodes:
            path = self.stem.with_name(self.stem.name + f".{node}.ndjson")
            stdout = stack.enter_context(path.open("wb"))
            stderr = stack.enter_context(path.with_suffix(".stderr").open("wb"))
            cmd = f'{self.bin[node]} pipe -i {self.interval} & p=$!; trap \'kill "$p" 2>/dev/null || :\' EXIT; read keep; kill "$p" 2>/dev/null || :; wait "$p" 2>/dev/null || :'
            proc = subprocess.Popen(SSH + [node, cmd], stdin=subprocess.PIPE, stdout=stdout, stderr=stderr)
            self.files[node] = path
            self.processes[node] = proc
            stack.callback(self.stop, proc)
        time.sleep(2.1)
        for node, path in self.files.items():
            if self.processes[node].poll() is not None or not path.stat().st_size:
                raise RuntimeError(f"macmon failed to produce samples on {node}: {path.with_suffix('.stderr').read_text()}")
        return self

    @staticmethod
    def stop(proc):
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def readings(self):
        for node, path in self.files.items():
            rows = []
            for ln in path.read_text().splitlines():
                if ln.endswith("}"):
                    r = json.loads(ln)
                    rows.append({"utc": datetime.fromisoformat(r["timestamp"]).timestamp(),
                                 "watts": r["gpu_power"], "mhz": r["gpu_freq_mhz"],
                                 "active_ratio": r.get("gpu_active_ratio")})
            yield node, rows

    def energy(self, rank):
        first = rank["request_utc"] + rank["ttft_s"]
        last = first + rank["decode_s"]
        time.sleep(1.2)
        raw = {node: window(rows, first+self.clock[node]["offset_s"], last+self.clock[node]["offset_s"])
               for node, rows in self.readings()}
        energy = sum(r["joules"] for r in raw.values())
        return {"cluster_gpu_w": energy/rank["decode_s"], "cluster_gpu_j_per_token": energy/63,
                "clock": self.clock, "interval_ms": self.interval, "nodes": raw}


def trial(label, model, mode, phase, ids, outputs, *, fabric="tb7", width=None,
          retain_trace=None, power=False, extra=None, meta=None):
    part = label[0]
    folder = RAW / part
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{label}.json"
    if dest.exists():
        cached = read(dest)
        if cached["status"] == "complete":
            return cached
        failed = dest.with_name(f"{dest.stem}.attempt-{time.time_ns()}.json")
        dest.replace(failed)
    started = datetime.now().astimezone().isoformat()
    record = dict(label=label, model=model, mode=mode, keepwarm=phase,
                  input_tokens=len(ids), output_tokens=outputs, fabric=fabric,
                  started=started, **(meta or {}))
    trace = folder / f"{label}.perfetto.json"
    try:
        record["mini06_free_bytes"] = disk_free()
        pp = mode in ("pp", "profile")
        spec = mode not in ("pp", "profile", "tp")
        dense = model == "q8"
        model_dir = MODELS / ("q8" if dense else "moe_q4_pp6" if spec else "moe_q4_pp7")
        fleet_path = ROOT / f"configs/cluster_{fabric}.json"
        fleet = read(fleet_path)
        opts = {"prompt_token_ids": ids, "decode_tokens": outputs, "prefill_last_only": True,
                "microbatch_size": width or (64 if dense else 32), "model_engine": "mlx_lm",
                "one_hop_ring": True, "timeout": 150}
        if pp:
            opts.update(warmup_pp=True, profile_router=mode == "profile")
        if dense and pp:
            opts["layer_ranges"] = read(ROOT / "docs/GATE6_MEASUREMENTS.json")["runs"]["q8_pp7"][0]["ranges"]
        elif dense:
            addresses = [None] * len(NODES)
            for edge in fleet["links"]:
                a, b = sorted(NODES.index(e["node"]) for e in edge)
                if a % 2 and b == a+1:
                    for e in edge:
                        addresses[NODES.index(e["node"])] = e["address"].split("/")[0]
            opts.update(layer_ranges=[[0,21],[21,42],[42,64]], warmup_spec_rounds=1,
                        gpu_keepwarm_phase=phase, tp_addresses=addresses)
        else:
            opts["layer_ranges"] = read(model_dir / "pp_stage.json")["layer_ranges"]
        if spec:
            opts.update(joint_verify=True, ring_joint=True, draft_model_dir=str(MODELS / "small"),
                        draft_depth=5 if mode == "adaptive" else int(mode[1:]), warmup_spec_rounds=1)
            if mode == "adaptive":
                opts.update(min_draft_k=1, max_draft_k=5, draft_conf_threshold=.60)
        opts.update(extra or {})
        case = "pp_overlap_bf16" if pp else "qwen35_tp_ring" if dense else "speculative"
        record["options"] = {k: v for k, v in opts.items() if k != "prompt_token_ids"}
        print("START", label, flush=True)
        with ExitStack() as stack:
            telemetry = Telemetry(folder / label).start(stack) if power else None
            fragments = run_case(case, 7, dict.fromkeys(NODES, str(model_dir)), mode="cluster",
                                 fleet_config=fleet_path, options=opts, trace_path=trace,
                                 heartbeat_timeout=150, workload_timeout=900, backend="mlx")
            ranks = [f["result"] for f in fragments]
            head = ranks[0]
            if len(head["generated_token_ids"]) != outputs:
                raise ValueError("incomplete token sequence")
            record.update(status="measured", ranks=ranks, run_id=fragments[0]["run_id"],
                          source_sha256=fragments[0]["source_sha256"],
                          metrics={"ttft_ms": 1000*head["ttft_s"], "decode_tps": (outputs-1)/head["decode_s"]})
            if part in ("A", "B"):
                record["parity"] = parity(head["generated_token_ids"], Q8_REF if dense else MOE_REF)
            if "prefill_s" in head:
                record["metrics"]["prefill_tps"] = len(ids)/head["prefill_s"]
            save(dest, record)
            if telemetry:
                record["gpu"] = telemetry.energy(head)
                record["metrics"].update({k: v for k, v in record["gpu"].items() if k.startswith("cluster_")})
            if retain_trace:
                retain_trace.parent.mkdir(parents=True, exist_ok=True)
                temp = retain_trace.with_suffix(".tmp")
                with trace.open("rb") as src, temp.open("wb") as dst:
                    with gzip.GzipFile(filename="", fileobj=dst, mode="wb", mtime=0, compresslevel=3) as zipped:
                        shutil.copyfileobj(src, zipped)
                temp.replace(retain_trace)
                document = read(trace)
                record["trace"] = {
                    "name": retain_trace.name,
                    "clocks": document["otherData"]["clocks"],
                    "events_by_rank": {str(i): sum(e["pid"] == i and e["ph"] == "X" for e in document["traceEvents"]) for i in range(7)},
                }
            trace.unlink()
        record["status"] = "complete"
        save(dest, record)
        print("DONE", label, record["metrics"], record.get("parity"), flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save(dest, record)
        print("FAILED", label, record["error"], flush=True)
        if "below guard" in str(exc):
            raise
        return record


def runs_a():
    for i in range(1, 11):
        configs = CONFIGS[:]
        random.Random(42+i).shuffle(configs)
        for model, mode, phase in configs:
            args = f"A_{i:02}_{model}_{mode}_{phase}", model, mode, phase, ORIG, 64
            result = trial(*args, power=model == "q8" and mode != "pp", meta={"trial": i})
            if result["status"] != "complete":
                trial(*args, power=model == "q8" and mode != "pp", meta={"trial": i})


def runs_b():
    for mode in ("k4", "k5"):
        for phase in ("off", "decode_only"):
            label = f"gate11_fig5_matched_{mode}_{'off' if phase == 'off' else 'warm'}"
            target = RAW / "B" / (label + ".perfetto.json.gz")
            trial(f"B_{mode}_{phase}", "q8", mode, phase, ORIG, 64, retain_trace=target)


def runs_d():
    tok = load_tokenizer(MODELS / "q8")
    tail = tok.encode("\n\n" + TASK, add_special_tokens=False)
    prefix = tok.encode((CASEBOOK + "\n\n") * 45)
    for length, width in ((2048, 32), (4096, 32), (8192, 32), (16384, 32), (16384, 128)):
        ids = prefix[:length-len(tail)] + tail
        assert len(ids) == length
        for model, n in (("q8", 3), ("moe", 5)):
            for i in range(1, n+1):
                pair = ("ready7", "tb7") if i % 2 else ("tb7", "ready7")
                for fabric in pair:
                    args = (f"D_{model}_{length}_{width}_{i}_{fabric}", model, "pp", "off", ids, 16)
                    kwargs = dict(fabric=fabric, width=width, meta={"trial": i})
                    if trial(*args, **kwargs)["status"] != "complete":
                        trial(*args, **kwargs)


if __name__ == "__main__":
    assert len(ORIG) == 509 and len(Q8_REF) == len(MOE_REF) == 64
    for part in sys.argv[1:]:
        {"A": runs_a, "B": runs_b, "D": runs_d}[part]()
