"""Offline fleet inventory tests. Every SSH invocation ends in the temporary directory."""

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import venv


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fleet_recon.py"


def test_offline_cli_mixed_fleet(tmp_path):
    config = tmp_path / "home" / ".ssh" / "config"
    config.parent.mkdir(parents=True)
    config.write_text(
        "Host unrelated\n  HostName ignored.invalid\n"
        "Host mini01\n  HostName one.invalid\n"
        "Host mini02 mini03\n  User inventory\n"
        "Host mini04\n  HostName four.invalid\n"
        "Host mini05\n  HostName five.invalid\n"
    )
    commands = tmp_path / "commands"
    commands.mkdir()
    ssh = commands / "ssh"
    ssh.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys, time
from pathlib import Path
log = Path(os.environ["SSH_STUB_DIR"])
alias, = [arg for arg in sys.argv[1:] if arg in ["mini01", "mini02", "mini03", "mini04", "mini05"]]
data = sys.stdin.read()
(log / (alias + ".json")).write_text(json.dumps({"args": sys.argv[1:], "probe": data}))
# A complete probe must begin while every other configured node can make progress.
deadline = time.monotonic() + 2.5
while len(list(log.glob("mini*.json"))) < 5:
    if time.monotonic() >= deadline:
        sys.exit("SSH probes did not run in parallel")
    time.sleep(0.01)
if alias == "mini02":
    print("ssh: connect refused", file=sys.stderr)
    sys.exit(255)
if alias == "mini04":
    time.sleep(15)
if alias == "mini05":
    print("MM_RECON_BEGIN\nmacos_version\t15.3", flush=True)
    time.sleep(15)
if alias == "mini03":
    print("MM_RECON_BEGIN\nmacos_version\t14.7\nsysctl: unavailable", flush=True)
    sys.exit(1)
print("""MM_RECON_BEGIN
macos_version\t15.5
iogpu_wired_limit_mb\t12288
vm_swapusage\ttotal = 1024.00M  used = 0.00M  free = 1024.00M
active_ip\t10.21.0.1
active_ip\tfd00::1
python312_path\t/opt/venvs/llm/bin/python3.12
mlx_version\t0.32.2
mlx_path\t/opt/venvs/llm/lib/python3.12/site-packages/mlx
huggingface_weight\t/test/cache/hub/model/snapshots/f00/model.safetensors
local_weight\t/test/Models/model with spaces.gguf
ips_done
python_done
hf_done
local_done
MM_RECON_END""")
''')
    ssh.chmod(0o755)
    env = {**os.environ, "HOME": str(config.parent.parent), "PATH": str(commands),
           "SSH_STUB_DIR": str(commands)}
    output = tmp_path / "checkout"
    output.mkdir()
    subprocess.run([sys.executable, "-I", str(SCRIPT), "--project-root", str(output), "--local-alias", "none"],
                   cwd=output, env=env, stdin=subprocess.DEVNULL, check=True, timeout=10)

    inventory = json.loads((output / "configs" / "cluster_detected.json").read_text())
    report = (output / "docs" / "FLEET_BASELINE.md").read_text()
    nodes = {row["alias"]: row for row in inventory["nodes"]}
    assert len(nodes) == len(inventory["nodes"]) == 7
    assert {name: row["status"] for name, row in nodes.items()} == {
        "mini01": "ok", "mini02": "unreachable", "mini03": "partial", "mini04": "unreachable",
        "mini05": "partial", "mini06": "unconfigured", "mini07": "unconfigured",
    }
    assert nodes["mini03"]["macos_version"] == "14.7"
    assert nodes["mini05"]["macos_version"] == "15.3"
    assert all(nodes[name]["issues"] for name in ("mini02", "mini03", "mini04", "mini05"))
    node = nodes["mini01"]
    assert node["macos_version"] == "15.5"
    assert int(node["iogpu_wired_limit_mb"]) == 12288
    assert "used = 0.00M" in node["vm_swapusage"]
    assert set(node["active_ips"]) == {"10.21.0.1", "fd00::1"}
    assert node["python312_path"] == "/opt/venvs/llm/bin/python3.12"
    assert node["mlx_version"] == "0.32.2"
    assert node["mlx_path"].endswith("site-packages/mlx")
    assert node["huggingface_weights"] == ["/test/cache/hub/model/snapshots/f00/model.safetensors"]
    assert node["local_weights"] == ["/test/Models/model with spaces.gguf"]
    assert all(name in report for name in nodes)
    assert "15.5" in report and "0.32.2" in report
    invocations = list(commands.glob("mini*.json"))
    assert len(invocations) == 5
    for entry in invocations:
        call = json.loads(entry.read_text())
        assert "BatchMode=yes" in " ".join(call["args"])
        assert "sw_vers" in call["probe"] and "vm.swapusage" in call["probe"]


def test_remote_probe_discovers_active_interfaces_and_weight_symlinks(tmp_path):
    home = tmp_path / "home"
    config = home / ".ssh" / "config"
    config.parent.mkdir(parents=True)
    config.write_text("Include parts/*.conf\nHost *\n  BatchMode yes\n")
    included = config.parent / "parts" / "nodes.conf"
    included.parent.mkdir()
    included.write_text('Host = mini0[56] !mini05\n  HostName six.invalid\n')
    commands = tmp_path / "bin"
    commands.mkdir()

    def shim(name, body):
        tool = commands / name
        tool.write_text("#!/bin/sh\n" + body + "\n")
        tool.chmod(0o755)

    # Run the emitted shell against synthetic macOS commands and a temporary filesystem.
    shim("ssh", "exec /bin/sh -s")
    shim("sw_vers", "printf '15.5\\n'")
    shim("sysctl", """case "$2" in
      iogpu.wired_limit_mb) echo 8192 ;;
      vm.swapusage) echo 'total = 1024.00M  used = 0.00M  free = 1024.00M' ;;
      *) exit 1 ;;
    esac""")
    shim("ifconfig", """cat <<'MOCK'
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST>
    inet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST>
    inet 10.21.0.6 netmask 0xffffff00
    inet6 fd00::6 prefixlen 64
    status: active
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST>
    inet 192.0.2.6 netmask 0xffffff00
    status: inactive
MOCK""")
    py = home / "minimesh" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    # Install the fake MLX distribution into an actual isolated site-packages.
    runtime = tmp_path / "probe-runtime"
    venv.EnvBuilder(with_pip=False).create(runtime)
    site = Path(sysconfig.get_path("purelib", vars={"base": str(runtime), "platbase": str(runtime)}))
    module = site / "mlx"
    module.mkdir(parents=True)
    # Version discovery should only need metadata and the module spec.
    (module / "__init__.py").write_text("raise RuntimeError('fixture must not initialize Metal')\n")
    dist = site / "mlx-0.32.2.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mlx\nVersion: 0.32.2\n")
    py.write_text(f"#!{runtime / 'bin/python'}\n" + """
import collections, importlib.metadata, importlib.util, sys
sys.executable = __file__
release = collections.namedtuple("Release", "major minor micro releaselevel serial")
sys.version_info = release(3, 12, 9, "final", 0)
exec(sys.stdin.read())
""")
    py.chmod(0o755)

    hub = tmp_path / "custom hub"
    model = hub / "models--test--fixture"
    blob = model / "blobs" / "abcdef"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"dummy")
    snapshot = model / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    hf_weight = snapshot / "model.safetensors"
    hf_weight.symlink_to(blob)
    (snapshot / "broken.safetensors").symlink_to(blob.parent / "missing")
    local = home / "Models" / "model with spaces.gguf"
    local.parent.mkdir()
    local.write_bytes(b"dummy")
    # Common alternate spelling or symlink to a slower volume must still be traversed once.
    if not (home / "models").exists():
        (home / "models").symlink_to(local.parent, target_is_directory=True)
    ignored = local.parent / ".git" / "noise.gguf"
    ignored.parent.mkdir()
    ignored.write_bytes(b"dummy")
    env = {**os.environ, "HOME": str(home), "PATH": str(commands), "HF_HUB_CACHE": str(hub),
           "VIRTUAL_ENV": str(py.parent.parent)}
    subprocess.run([sys.executable, "-I", str(SCRIPT), "--project-root", str(tmp_path),
                    "--local-alias", "none"], env=env, stdin=subprocess.DEVNULL, check=True, timeout=8)
    report = json.loads((tmp_path / "configs" / "cluster_detected.json").read_text())
    node, = [n for n in report["nodes"] if n["status"] != "unconfigured"]
    assert (node["alias"], node["status"], node["issues"]) == ("mini06", "ok", [])
    assert set(node["active_ips"]) == {"10.21.0.6", "fd00::6"}
    assert node["python312_path"] == str(py)
    assert (node["mlx_version"], node["mlx_path"]) == ("0.32.2", str(module))
    assert node["huggingface_weights"] == [str(hf_weight)]
    observed, = node["local_weights"]
    assert local.samefile(observed)
