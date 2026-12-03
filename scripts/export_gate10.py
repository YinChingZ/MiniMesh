"""Export the verified Gate 10 delta directly from the annotated freeze tag."""

import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "v1.1-paper-freeze"
FILES = (
    "configs/public_bench16.json",
    "docs/GATE10_PUBLIC_BENCH_AND_SCALING.md",
    "docs/MINIMESH_FINAL_SUMMARY.md",
    "docs/gate10_public16_results.json",
    "docs/gate10_public16_moe_histograms.json",
    "docs/gate10_long_context.json",
    "docs/gate10_draft_pareto.json",
)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def export():
    assert git("cat-file", "-t", TAG).strip() == b"tag"
    commit = git("rev-parse", TAG + "^{}").decode().strip()
    payload = {name: git("show", commit + ":" + name) for name in FILES}
    data = json.loads(payload["docs/gate10_public16_results.json"])
    hist = json.loads(payload["docs/gate10_public16_moe_histograms.json"])
    long_context = json.loads(payload["docs/gate10_long_context.json"])["comparisons"]
    draft = json.loads(payload["docs/gate10_draft_pareto.json"])
    manifest = {
        "tag": TAG,
        "commit": commit,
        "parent_freeze": git("rev-parse", "v1.0-paper-freeze^{}").decode().strip(),
        "files": {
            p: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
            for p, v in payload.items()
        },
        "headline": {
            "public16": [r for r in data["summary"] if r["dataset"] == "全部"],
            "moe_router": hist["summary"]["全部"],
            "long_context_pairs": len(long_context),
            "long_context_verified": sum(
                r["parity"] is not None and r["parity"]["equal"] == 16
                for r in long_context
            ),
            "long_context_runs_blocked": sum(
                r[k]["status"] == "memory_blocked"
                for r in long_context
                for k in ("tb7", "ready7")
            ),
            "draft_trials": draft["measured"],
            "xmid_admission": draft["xmid_audit"]["plans"],
            "regression": data["regression"],
            "preflight": data["preflight"],
            "mini06_free": {
                k: v for k, v in data["mini06_disk"].items() if k != "samples"
            },
        },
    }
    payload["MANIFEST_v1.1.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    path = ROOT / "exports/MiniMesh_Paper_Bundle_v1.1_gate10.tar.gz"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with (
        tmp.open("wb") as dst,
        gzip.GzipFile(fileobj=dst, filename="", mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, content in payload.items():
            hdr = tarfile.TarInfo(name)
            hdr.size = len(content)
            tar.addfile(hdr, io.BytesIO(content))
    with tarfile.open(tmp) as tar:
        assert set(tar.getnames()) == set(payload)
        for name, content in payload.items():
            assert tar.extractfile(name).read() == content
    tmp.replace(path)
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    export()
