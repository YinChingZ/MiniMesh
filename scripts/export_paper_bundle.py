"""Export the tagged evidence snapshot and verify the archive against its manifest."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "v1.0-paper-freeze"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "exports")
    args = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if git("rev-parse", TAG + "^{commit}") != commit or git("cat-file", "-t", TAG) != "tag":
        raise ValueError("export requires HEAD at the annotated freeze tag")
    args.output.mkdir(parents=True, exist_ok=True)
    name = "paper_bundle_v1"
    archive = args.output / "MiniMesh_Paper_Bundle_v1.tar.gz"
    if archive.exists() or (args.output / name).exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output) as staging:
        phase = Path(staging)
        bundle = phase / name

        def copy(source, target):
            rel = source.relative_to(ROOT).as_posix()
            if git("status", "--porcelain", "--", rel) or not git("ls-files", "--", rel):
                raise ValueError(f"source differs from freeze or is untracked: {rel}")
            dest = bundle / target
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dest)

        doc = ROOT / "docs"
        for src in [
            *doc.glob("GATE*.md"),
            doc / "MINIMESH_FINAL_SUMMARY.md",
            doc / "FLEET_BASELINE.md",
            doc / "CLUSTER_RUN.md",
            doc / "EP_PREFLIGHT.md",
            doc / "EP_WIDTH_CROSSOVER.md",
        ]:
            copy(src, "docs/" + src.name)
        for src in [*doc.glob("*.json"), *doc.glob("*.json.gz")]:
            copy(src, "data/" + src.name)
        for src in (doc / "historical_raw").rglob("*"):
            if not src.is_file():
                continue
            copy(src, Path("data") / src.relative_to(doc / "historical_raw"))
        for src in (doc / "figures").glob("gate9*"):
            copy(src, "docs/figures/" + src.name)
        copy(ROOT / "configs/paper_prompts.json", "data/paper_prompts.json")
        for prefix in [
            "gate8c_q8_direct_base_t1",
            "gate8c_q8_direct_k4_t1",
            "gate9_q8_orig_tp_decode_only_1",
            "gate9_q8_orig_k5_decode_only_1",
            "gate8c_k3_tb7_509_1s_t1",
            "gate8b_uniform_hybrid7_509_7s_t1",
        ]:
            src = ROOT / "traces" / (prefix + ".perfetto.json.gz")
            with gzip.open(src) as f:
                events = json.load(f)["traceEvents"]
            assert {e["pid"] for e in events if e["name"] == "process_name"} == set(range(7))
            copy(src, "traces_selected/" + src.name)

        # Update local evidence links for a portable reading copy. Keep the
        # source report digest so its tagged version can be identified exactly.
        report_hashes = {}

        def evidence_link(match):
            label, ref = match.groups()
            if ref.startswith(("https://", "http://", "#")) or (bundle / "docs" / ref).is_file():
                return match.group(0)
            filename = Path(ref).name
            for folder in ("traces_selected", "data"):
                if (bundle / folder / filename).is_file():
                    return f"[{label}](../{folder}/{filename})"
            origin = (doc / ref).resolve()
            if origin.is_relative_to(ROOT) and origin.is_file() and origin.suffix == ".py":
                copy(origin, origin.relative_to(ROOT))
                return match.group(0)
            return f"{label} (`{ref}`)"

        for report in (bundle / "docs").glob("*.md"):
            report_hashes[report.name] = sha(report)
            report.write_text(re.sub(r"\[([^\]\n]+)\]\(([^)]+)\)", evidence_link, report.read_text()))

        def data(file):
            return json.loads((doc / file).read_text())

        energy = data("gate9_energy.json")["summary"]
        versions = data("gate9_environment.json")
        with gzip.open(doc / "GATE8C_MEASUREMENTS.json.gz") as f:
            moe_rate = json.load(f)["moe_summary"]["k3"]["rate"]
        head = {
            "energy_509_64": energy,
            "dvfs_thresholds": data("gate9_dvfs_sweep.json")["observed_latency_thresholds"],
            "generalization_128": data("gate9_multiprompt_results.json")["metrics"],
            "parity_checks": data("gate9_multiprompt_results.json")["checks"],
            "routing": {
                k: v["metrics"] for k, v in data("gate9_multiprompt_moe_histograms.json").items()
            },
            "stock": data("gate9_external_baseline.json")["summary"],
            "moe_orig_k3_decode_tps": moe_rate,
        }
        for row in energy:
            if row["phase"] == "decode_only":
                prefix = "q8_" + row["mode"] + "_decode_only_"
                for metric in ("decode_tps", "ttft_ms", "decode_j_per_tok", "cluster_gpu_w"):
                    head[prefix + metric] = row[metric]
        head["pooled_moe_prefill_top16_decode_coverage_fraction"] = head["routing"]["pooled"][
            "decode_mass_on_prefill_top16"
        ]
        head["pytest_passed"] = data("gate9_regression.json")["passed"]
        files = {
            f.relative_to(bundle).as_posix(): {"bytes": f.stat().st_size, "sha256": sha(f)}
            for f in sorted(bundle.rglob("*"))
            if f.is_file()
        }
        manifest = {
            "git_commit": commit,
            "tag": TAG,
            "tag_object": git("rev-parse", TAG),
            "environment": versions,
            "headline_metrics": head,
            "files": files,
            "tagged_report_sha256": report_hashes,
            "checksum_scope": "Every payload file. MANIFEST.json itself is authenticated by its tar member SHA256 PAX header.",
            "layout": "Reading copies link to local measurements and selected traces. Other historical trace references retain their repository path as text.",
        }
        m = bundle / "MANIFEST.json"
        m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        tmp = phase / archive.name
        with tarfile.open(tmp, "w:gz", compresslevel=6) as tar:
            for f in sorted(bundle.rglob("*")):
                if f.is_file():
                    info = tar.gettarinfo(str(f), arcname=name + "/" + f.relative_to(bundle).as_posix())
                    info.pax_headers["MINIMESH.sha256"] = sha(f)
                    with f.open("rb") as fd:
                        tar.addfile(info, fd)
        with tarfile.open(tmp, "r:gz") as tar:
            expected = {name + "/" + k: v["sha256"] for k, v in files.items()}
            expected[name + "/MANIFEST.json"] = sha(m)
            assert set(tar.getnames()) == set(expected)
            for member in tar:
                digest = hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
                if digest != expected[member.name] or digest != member.pax_headers["MINIMESH.sha256"]:
                    raise ValueError(member.name)
        bundle.rename(args.output / name)
        tmp.rename(archive)
    print(archive, archive.stat().st_size, sha(archive))


if __name__ == "__main__":
    main()
