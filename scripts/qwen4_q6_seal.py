"""Build and independently verify the staged Qwen4 release inventory."""

import argparse
from hashlib import file_digest
import gzip
import json
from pathlib import Path
import re
import tarfile

DELTA = "q6_v2_1_delta"
NODES = {f"mini{i:02d}" for i in range(1, 8)}
ROOTSUMS = "SHA256SUMS_V2_1.txt"
EXPECTED_CONTEXTS = {"4096": 5, "16384": 5, "32768": 3}
ABLATED = {f"ablation_{stage}_k{k}" for stage in ("s2", "pipe2") for k in (0, 2)}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse_index(path):
    entries = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() in entries:
            raise ValueError(f"invalid checksum entry {name}")
        if re.fullmatch(r"[0-9a-f]{64}", sha) is None:
            raise ValueError(f"invalid checksum for {name}")
        entries[relative.as_posix()] = sha
    return entries


def index(root, output):
    files = sorted(path for path in root.rglob("*") if path.is_file() and path != output)
    if any(path.is_symlink() for path in files):
        raise ValueError(f"staged payload contains a symlink in {root}")
    output.write_text("".join(f"{digest(path)}  {path.relative_to(root).as_posix()}\n" for path in files))
    return len(files)


def verify(root, path):
    entries = parse_index(path)
    for name, sha in entries.items():
        if digest(root / name) != sha:
            raise ValueError(f"checksum mismatch {name}")
    return entries


def data_checks(root):
    q6 = root / DELTA
    gate = read(q6 / "acceptance_gate_6_1.json")
    original = read(q6 / "pub16_128_summary.json")
    ablation = read(q6 / "ablation_orig64_n5.json")
    pairs = read(q6 / "paired_long_context_fieller.json")
    pareto = read(q6 / "light_batch_pareto.json")
    if not gate["admit_q6_2"] or not original["same_shape_stock_pass"] or not original["zero_swapout"]:
        raise ValueError("Q6 admission or Pub16 parity is incomplete")
    if set(ablation) != ABLATED or set(pairs) != set(EXPECTED_CONTEXTS) or set(pareto) != {"1", "2", "4"}:
        raise ValueError("Q6.2 inventory is incomplete")
    expected = [(v, 5) for v in ablation.values()] + [(v, 3) for v in pareto.values()]
    for context, count in EXPECTED_CONTEXTS.items():
        row = pairs[context]
        if row["n"] != count or len(row["pairs"]) != count:
            raise ValueError(f"paired sample count differs at {context}")
        for pair in row["pairs"]:
            if set(pair) != {"tb4", "gige"}:
                raise ValueError("incomplete network pair")
            expected.extend((values, 1) for values in pair.values())
    sources = set()
    wired_peak = 0
    for group, count in expected:
        if len(group["rows"]) != count or group["summary"]["swapout_bytes"] != 0:
            raise ValueError(f"invalid sample count or swap activity in {group['source']}")
        source = group["source"]
        if source in sources:
            raise ValueError(f"duplicate measurement group {source}")
        sources.add(source)
        run = root / source
        codes = read(run / "returncodes.json")
        if set(codes) != NODES or any(codes.values()):
            raise ValueError(f"incomplete rank group {source}")
        for node in NODES:
            with (run / node / "memory.jsonl").open() as stream:
                samples = [json.loads(line) for line in stream]
            if not samples or any("abort" in s for s in samples):
                raise ValueError(f"guard interrupted {source}/{node}")
            peak = max(s["system_wired_bytes"] for s in samples) / 2**20
            if peak >= 12000 or samples[-1]["swapout_bytes"] != samples[0]["swapout_bytes"]:
                raise ValueError(f"host memory limit in {source}/{node}")
            wired_peak = max(wired_peak, peak)
            with (run / node / "macmon.jsonl").open() as stream:
                if not any("sample" in json.loads(line) for line in stream):
                    raise ValueError(f"missing device telemetry in {source}/{node}")
    return dict(formal_trials=sum(count for _, count in expected), measured_groups=len(sources),
                system_peak_wired_MiB=wired_peak, swapout_bytes=0)


def prepare(root, commit):
    q6 = root / DELTA
    prior = read(root / "MANIFEST_v2.json")
    historical = verify(root, root / "SHA256SUMS_ROOT.txt")
    measurement = data_checks(root)
    tests = read(q6 / "regression/q6_finish_regression.json")
    if tests["v1_passed"] != 508 or tests["qwen4_passed"] != 60 or not tests["protected_refs_unchanged"] \
            or not tests["v1_fingerprints_unchanged"]:
        raise ValueError("regression acceptance unavailable")
    closing = read(q6 / "regression/q6_finish_closing.json")
    if set(closing) != NODES or any(closing[n]["free_bytes"] < 18 * 2**30 for n in ("mini01", "mini07")):
        raise ValueError("closing disk requirement not met")
    gate = read(q6 / "acceptance_gate_6_1.json")["6.1C"]
    ablation = read(q6 / "ablation_orig64_n5.json")
    paired = read(q6 / "paired_long_context_fieller.json")
    pareto = read(q6 / "light_batch_pareto.json")
    public = read(q6 / "pub16_128_summary.json")["summary"]["All 16"]
    write(root / "headline_summary_v2_1.json", dict(
        git_commit=commit, measured=measurement, calibrated_cold_gate=gate["cold_attempts"][gate["cold_candidate"]],
        frozen_s2_ttft_seconds=gate["frozen_s2_ttft_seconds"], frozen_s2_system_pageins=gate["frozen_s2_system_pageins"],
        pagein_gate=gate["pagein_gate"], measurement_scope=gate["measurement_scope"],
        orig64={name: row["summary"] for name, row in ablation.items()},
        paired_contexts={name: {key: row[key] for key in ("n", "tb4_over_gige", "gige_over_tb4",
                                                         "tb4_ttft_s", "gige_ttft_s")}
                         for name, row in paired.items()},
        light_batch={name: row["summary"] for name, row in pareto.items()}, pub16=public,
    ))
    child = q6 / "SHA256SUMS.txt"
    q6_count = index(q6, child)
    verify(q6, child)
    sections = {}
    for name in (*prior["thematic_directories"], DELTA):
        directory = root / name
        report = directory / "SHA256SUMS.txt"
        items = verify(directory, report)
        if name == DELTA and len(items) != q6_count:
            raise ValueError("Q6 inventory count changed")
        sections[name] = dict(checksum_records=len(items), child_manifest_verified=True,
                              child_manifest_sha256=digest(report),
                              files_including_child_manifest=sum(p.is_file() for p in directory.rglob("*")))
    write(root / "MANIFEST_v2_1.json", dict(
        status="sealed",
        branch="feat/qwen4-35b", git_commit=commit, thematic_directories=sections,
        auxiliary_runtime_directory="q2_runtime", frozen_root_checks_verified=len(historical),
        protected_refs=prior["protected_refs"], regression=f"{DELTA}/regression/q6_finish_regression.json",
        measured=measurement, closing_disk=closing,
        double_blind_audit=f"{DELTA}/regression/double_blind_q6_finish.json",
        cold_gate=f"{DELTA}/acceptance_gate_6_1.json",
        sources=[f"{DELTA}/{name}" for name in ("ablation_orig64_n5.json", "paired_long_context_fieller.json",
                                               "light_batch_pareto.json", "pub16_128_summary.json",
                                               "expert_union_and_saturation_v2_1.json",
                                               "uma_pagecache_accounting_v2_1.json")],
    ))
    index(root, root / ROOTSUMS)
    verify(root, root / ROOTSUMS)


def package(root, archive):
    audit = read(root / DELTA / "regression/double_blind_q6_finish.json")
    if audit["status"] != "PASS" or audit["violating_or_unresolved"] != 0:
        raise ValueError("missing passing final scan")
    entries = verify(root, root / ROOTSUMS)
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if (set(entries) | {ROOTSUMS}) != actual:
        raise ValueError("archive inventory differs from checksum scope")
    for name in actual:
        if not name.endswith(".safetensors") or (root / name).stat().st_size < 100 * 2**20:
            continue
        raise ValueError(f"unexpected large tensor file {name}")
    part = archive.with_suffix(archive.suffix + ".part")
    with part.open("xb") as payload, gzip.GzipFile(fileobj=payload, mode="wb", compresslevel=1, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", dereference=True) as bundle:
            for name in sorted(actual):
                bundle.add(root / name, arcname=f"{root.name}/{name}", recursive=False)
    seen = {}
    with tarfile.open(part, "r|gz") as bundle:
        for member in bundle:
            parts = member.name.split("/", 1)
            if len(parts) != 2 or parts[0] != root.name or not member.isfile() or parts[1] in seen:
                raise ValueError("unexpected package member")
            with bundle.extractfile(member) as stream:
                seen[parts[1]] = file_digest(stream, "sha256").hexdigest()
    if seen != {**entries, ROOTSUMS: digest(root / ROOTSUMS)}:
        raise ValueError("contents of the compressed package differ from the release inventory")
    if archive.exists():
        raise FileExistsError(archive)
    part.rename(archive)
    return dict(archive=str(archive), bytes=archive.stat().st_size, sha256=digest(archive),
                verified_payload_files=len(entries), archive_members=len(seen), status="PASS")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "package"))
    cli.add_argument("staged_bundle", type=Path)
    cli.add_argument("commit_or_archive")
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(args.staged_bundle, args.commit_or_archive)
    else:
        print(json.dumps(package(args.staged_bundle, Path(args.commit_or_archive)), indent=2))
