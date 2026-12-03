#!/usr/bin/env python3
"""Collect a read-only MiniMesh baseline using the workstation's OpenSSH configuration."""

import argparse
import concurrent.futures
import datetime as dt
import fnmatch
import glob
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import tempfile


ALIASES = tuple(f"mini{i:02d}" for i in range(1, 8))
TIMEOUT = 3
BEGIN = "MM_RECON_BEGIN"
END = "MM_RECON_END"

# Stock macOS utilities perform the inventory even if Python 3.12 is absent.
# Importing metadata avoids initializing Metal; -B disables bytecode writes.
PROBE = r"""
printf '%s\n' MM_RECON_BEGIN
export LC_ALL=C
PATH="${PATH:-/usr/bin:/bin}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PATH
field() {
    value=$("$@" 2>/dev/null) && [ -n "$value" ] && printf '%s\t%s\n' "$key" "$value"
}
key=macos_version; field sw_vers -productVersion
key=iogpu_wired_limit_mb; field sysctl -n iogpu.wired_limit_mb
key=vm_swapusage; field sysctl -n vm.swapusage
if interfaces=$(ifconfig -a 2>/dev/null); then
    printf '%s\n' "$interfaces" | awk '
        function flush( i) { if (active) for (i=1;i<=n;i++) print "active_ip\t" ips[i]; n=0 }
        /^[^[:space:]]/ { flush(); active=(/(<|,)UP(,|>)/ && $1 !~ /^lo[0-9]+:/) }
        $1=="inet" || $1=="inet6" { ips[++n]=$2 }
        $1=="status:" && $2=="inactive" { active=0 }
        END { flush() }
    '
    printf '%s\n' ips_done
fi

seen='|'
best=0
for py in "${VIRTUAL_ENV:-/nonexistent}/bin/python" \
    "$HOME/minimesh/.venv/bin/python" "$HOME/MiniMesh/.venv/bin/python" "$HOME/.venv/bin/python" \
    "$HOME/.venvs"/*/bin/python3.12 "$HOME/.virtualenvs"/*/bin/python3.12 "$HOME/venvs"/*/bin/python3.12 \
    "$(command -v python3.12)" /opt/homebrew/opt/python@3.12/bin/python3.12 \
    /usr/local/opt/python@3.12/bin/python3.12 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
    "$HOME/.pyenv/versions"/3.12*/bin/python3.12 \
    "$HOME/.local/share/uv/python"/cpython-3.12*/bin/python3.12 \
    "$HOME/miniforge3"/envs/*/bin/python3.12 "$HOME/miniconda3"/envs/*/bin/python3.12; do
    [ -x "$py" ] && [ -f "$py" ] || continue
    case "$seen" in *"|$py|"*) continue ;; esac
    seen="$seen$py|"
    fields=$("$py" -B - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    sys.exit(4)
print("python312_path\t" + sys.executable)
import importlib.metadata, importlib.util
try:
    version = importlib.metadata.version("mlx")
except importlib.metadata.PackageNotFoundError:
    sys.exit(3)
print("mlx_version\t" + version)
spec = importlib.util.find_spec("mlx")
paths = list(spec.submodule_search_locations or ()) if spec else []
if paths:
    print("mlx_path\t" + paths[0])
elif spec and spec.origin:
    print("mlx_path\t" + spec.origin)
sys.exit(0 if (version == "0.32.2" and spec) else 2)
PY
    )
    case $? in 0) score=3 ;; 2) score=2 ;; 3) score=1 ;; *) continue ;; esac
    if [ "$score" -gt "$best" ]; then printf '%s\n' "$fields"; best=$score; fi
    [ "$score" -lt 3 ] || break
done
printf '%s\n' python_done

# Only snapshots contain identifiable HF filenames. Avoid the large blob store,
# git/venv trees and disk-wide walks; follow named roots and actual weight files.
scan() {
    kind=$1; shift
    scanned='|'
    for root in "$@"; do
        [ -d "$root" ] || continue
        # Common spellings such as ~/models and ~/Models can refer to one
        # directory on APFS. Also support a model root linked to an external disk.
        id=$(stat -Lf '%d:%i' "$root" 2>/dev/null) || id=$(stat -Lc '%d:%i' "$root" 2>/dev/null)
        if [ -n "$id" ]; then
            case "$scanned" in *"|$id|"*) continue ;; esac
            scanned="$scanned$id|"
        fi
        printf '%s\t%s\n' "${kind}_root" "$root"
        find -H "$root" \( -name .git -o -name .venv -o -name __pycache__ \) -prune -o \
            \( -type f -o -type l \) \( -iname '*.safetensors' -o -iname '*.gguf' \
            -o -iname '*.bin' -o -iname '*.pth' -o -iname '*.pt' -o -iname '*.npz' \) \
            -exec /bin/sh -c 'tag=$1; shift; for f do
                [ ! -f "$f" ] || printf "%s\t%s\n" "$tag" "$f"
            done' sh "${kind}_weight" {} + || printf 'issue\t%s_weight scan incomplete at %s\n' "$kind" "$root"
    done
}
hfhome=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
hub=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$hfhome/hub}}
scan huggingface "$hub"/models--*/snapshots "$HOME/.cache/huggingface/hub"/models--*/snapshots
printf '%s\n' hf_done
scan local "$HOME/models" "$HOME/Models" "$HOME/minimesh/models" "$HOME/MiniMesh/models" \
    "$PWD/models" "${MINIMESH_MODEL_DIR:-}" \
    "$HOME/.lmstudio/models" "$HOME/.cache/lm-studio/models" "$HOME/.cache/mlx"
printf '%s\n' local_done MM_RECON_END
"""


def configured_aliases(config):
    """Enumerate mini-prefixed Host patterns and expand user-config Include globs."""
    found, issues = set(), []
    origin = config.parent

    def read(path, stack, candidates):
        try:
            resolved = path.resolve()
            if resolved in stack or len(stack) >= 16:
                issues.append(f"Skipped recursive or overly deep SSH Include at {path}")
                return
            lines = path.read_text().splitlines()
        except (OSError, UnicodeError, RuntimeError) as error:
            issues.append(f"Cannot read {path}: {error}")
            return
        active = set(candidates)
        for number, line in enumerate(lines, 1):
            try:
                # OpenSSH accepts 'Host=mini01', 'Host = mini01' and whitespace.
                clean = re.sub(r"^(\s*[\w]+)\s*=\s*", r"\1 ", line)
                words = shlex.split(clean, comments=True)
            except ValueError as error:
                issues.append(f"Invalid SSH directive at {path}:{number}: {error}")
                continue
            if not words:
                continue
            directive = words.pop(0).lower()
            if directive == "host":
                patterns = [word.lower() for word in words]
                active = {alias for alias in candidates
                          if any(fnmatch.fnmatchcase(alias, p) for p in patterns if not p.startswith("!"))
                          and not any(fnmatch.fnmatchcase(alias, p[1:]) for p in patterns if p.startswith("!"))}
                fleet_patterns = [p for p in patterns if p.startswith("mini")]
                found.update(a for a in active if any(fnmatch.fnmatchcase(a, p) for p in fleet_patterns))
            elif directive == "match":
                # Evaluating OpenSSH Match exec would run arbitrary local commands.
                active = set(candidates) if [w.lower() for w in words] == ["all"] else set()
            elif directive == "include" and active:
                for pattern in words:
                    target = Path(os.path.expanduser(pattern))
                    if not target.is_absolute():
                        target = origin / target
                    for match in sorted(glob.glob(str(target))):
                        read(Path(match), stack | {resolved}, active)

    read(config, set(), set(ALIASES))
    return found, issues


def empty_node(alias):
    return dict(alias=alias, status="unconfigured", transport=None, macos_version=None,
                iogpu_wired_limit_mb=None, vm_swapusage=None, active_ips=[], python312_path=None,
                mlx_version=None, mlx_path=None, huggingface_weights=[], local_weights=[],
                huggingface_roots=[], local_roots=[], completed_checks=[], issues=[])


def text_output(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")


def probe_node(alias, config, local):
    node = empty_node(alias)
    node["transport"] = "local" if local else "ssh"
    command = ["/bin/sh", "-s"] if local else [
        "ssh", "-F", str(config), "-T", "-S", "none", "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=3", "-o", "ConnectionAttempts=1",
        "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
        "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
        "-o", "PermitLocalCommand=no", "-o", "RemoteCommand=none", alias, "/bin/sh -s",
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                              start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(PROBE, timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                # Bound shell pipelines and SSH proxy helpers as well as their leader.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
            if process.returncode:
                node["issues"].append(f"Probe exited with status {process.returncode}")
    except subprocess.TimeoutExpired as error:
        stdout, stderr = text_output(error.stdout), text_output(error.stderr)
        node["issues"].append(f"Probe exceeded {TIMEOUT}s deadline")
    except OSError as error:
        stdout, stderr = "", str(error)
    if stderr.strip():
        node["issues"].append(stderr.strip()[:600])
    lines = stdout.splitlines()
    if lines and not stdout.endswith("\n"):
        lines.pop()  # A deadline can cut a field mid-value.
    if BEGIN not in lines:
        node["status"] = "unreachable"
        node["issues"].append("Inventory probe did not start")
        return node
    finished = False
    lists = {"active_ip": "active_ips", "local_weight": "local_weights",
             "huggingface_weight": "huggingface_weights", "local_root": "local_roots",
             "huggingface_root": "huggingface_roots"}
    checks = {"ips_done", "python_done", "hf_done", "local_done"}
    for line in lines[lines.index(BEGIN) + 1:]:
        if line == END:
            finished = True
            break
        key, sep, value = line.partition("\t")
        if key in checks and not sep:
            node["completed_checks"].append(key)
        elif key in lists and value:
            node[lists[key]].append(value)
        elif key in ("macos_version", "vm_swapusage", "python312_path", "mlx_path", "mlx_version") and value:
            node[key] = value
        elif key == "iogpu_wired_limit_mb" and value.isascii() and value.isdigit() and len(value) < 20:
            node[key] = int(value)
        elif key == "issue" and value:
            node["issues"].append(value)
    for key in lists.values():
        node[key] = sorted(set(node[key]))
    for kind, marker in (("huggingface", "hf_done"), ("local", "local_done")):
        if marker in node["completed_checks"] and any(s.startswith(kind + "_weight ") for s in node["issues"]):
            node["completed_checks"].remove(marker)
    if not finished:
        node["issues"].append("Probe ended before all checks completed")
    for field in ("macos_version", "iogpu_wired_limit_mb", "vm_swapusage", "python312_path", "mlx_path"):
        if node[field] is None:
            node["issues"].append(f"{field} unavailable")
    for check in sorted(checks.difference(node["completed_checks"])):
        node["issues"].append(f"{check.removesuffix('_done')} scan incomplete")
    if node["mlx_version"] != "0.32.2":
        node["issues"].append("MLX 0.32.2 unconfirmed")
    node["status"] = "partial" if node["issues"] else "ok"
    return node


def collect(config, local_alias):
    aliases, issues = configured_aliases(config)
    if local_alias == "auto":
        local_alias = "mini01" if socket.gethostname().split(".")[0].lower() == "mini01" else None
    nodes = {alias: empty_node(alias) for alias in ALIASES}
    targets = aliases | ({"mini01"} if local_alias == "mini01" else set())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(targets))) as workers:
        jobs = {workers.submit(probe_node, alias, config, alias == local_alias): alias
                for alias in targets}
        for job in concurrent.futures.as_completed(jobs):
            nodes[jobs[job]] = job.result()
    for alias, node in nodes.items():
        node["ssh_configured"] = alias in aliases
    return {"observed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "ssh_config": str(config), "probe_timeout_seconds": TIMEOUT,
            "config_issues": issues, "nodes": list(nodes.values())}


def markdown(report):
    def cell(value):
        return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("`", "\\`")

    lines = ["# MiniMesh fleet baseline", "", f"Observed at {report['observed_at_utc']}. "
             f"Each configured host had a {TIMEOUT}-second probe deadline.", "",
             "| Alias | Status | Probe | macOS | Wired limit (MB) | Active IPs |",
             "|---|---|---|---|---:|---|"]
    for node in report["nodes"]:
        values = [node["alias"], node["status"], node["transport"], node["macos_version"],
                  node["iogpu_wired_limit_mb"], ", ".join(node["active_ips"]) or None]
        lines.append("| " + " | ".join(cell(v) if v is not None else "—" for v in values) + " |")
    if report["config_issues"]:
        lines += ["", "## Configuration observations", ""]
        lines.extend(f"- {cell(issue)}" for issue in report["config_issues"])
    for node in report["nodes"]:
        if node["status"] == "unconfigured":
            continue
        lines += ["", f"## {node['alias']}", ""]
        for label, key in (("Swap usage", "vm_swapusage"), ("Python 3.12 path", "python312_path"),
                           ("MLX version", "mlx_version"), ("MLX package path", "mlx_path")):
            lines.append(f"- {label} — {cell(node[key]) if node[key] else 'unknown'}")
        for label, key, check in (("Hugging Face snapshot weights", "huggingface", "hf_done"),
                                  ("Local model weights", "local", "local_done")):
            weights = node[key + "_weights"]
            if check not in node["completed_checks"]:
                status = f"{len(weights)} observed, inventory incomplete"
            else:
                status = f"{len(weights)} observed in the named cache and model directories"
            lines += ["", f"### {label}", "", status + "."]
            if weights:
                lines += [""]
                lines.extend(f"- {cell(path)}" for path in weights)
        if node["issues"]:
            lines += ["", "### Probe observations", ""]
            lines.extend(f"- {cell(issue)}" for issue in node["issues"])
    return "\n".join(lines) + "\n"


def replace_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        try:
            output.write(content)
            output.close()
            os.replace(output.name, path)
        finally:
            Path(output.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-config", type=Path, default=Path.home() / ".ssh/config")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--local-alias", choices=("auto", "mini01", "none"), default="auto",
                        help="use the local machine for mini01, automatically when its short hostname is mini01")
    args = parser.parse_args(argv)
    report = collect(args.ssh_config.expanduser().absolute(), args.local_alias)
    root = args.project_root.expanduser()
    replace_text(root / "configs/cluster_detected.json", json.dumps(report, indent=2) + "\n")
    replace_text(root / "docs/FLEET_BASELINE.md", markdown(report))
    print(" ".join(f"{n['alias']}={n['status']}" for n in report["nodes"]))


if __name__ == "__main__":
    main()
