"""Launch one measured Qwen4 trial group and collect every rank's raw files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import shlex
import subprocess
from time import sleep

from scripts.qwen4_q2_fleet_shards import PYTHON, command, require_edge


def capture(node, run_dir, target):
    script = f"export LC_ALL=C; cd {shlex.quote(str(run_dir))} && tar -cf - ."
    target.mkdir()
    sender = subprocess.Popen(["ssh", "-oBatchMode=yes", node, script], stdout=subprocess.PIPE)
    try:
        subprocess.run(["tar", "-xf", "-", "-C", str(target)], stdin=sender.stdout, check=True)
    finally:
        sender.stdout.close()
        if sender.wait(timeout=15) != 0:
            raise RuntimeError(f"raw output collection failed from {node}")


def stop_rank(node, run_dir):
    script = f"""
        path={shlex.quote(str(run_dir))}
        [ -f "$path/rank.pid" ] || exit 0
        read -r pid < "$path/rank.pid"
        case "$pid" in ''|*[!0-9]*) exit 1 ;; esac
        case "$(ps -p "$pid" -o command=)" in
            *" --output $path "*) kill -TERM "$pid" ;;
        esac
    """
    subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=4", node, script],
                   check=True, timeout=6)


def run(cluster, plane, stage_root, trial_config, port, output, runtime, *, mtp_k=0, audit_logits=False, q4_guard=False,
        rank_module="scripts.qwen4_q2_rank", verify_mode=None, disk_reserve_gib=None):
    topology = json.loads(cluster.read_text())
    if plane == "tb4":
        for edge in topology["links"]:
            require_edge(edge)
    output.mkdir(parents=True, exist_ok=False)
    nodes = topology["nodes"]
    names = [node["alias"] for node in nodes]
    children = []
    arguments = []
    failed = False
    remote_dir = runtime / output.name
    with ExitStack() as stack:
        for rank, node in enumerate(names):
            local = rank == 0
            target = output / node if local else remote_dir
            args = ["-m", rank_module, "--stage", str(stage_root / f"rank_{rank}"),
                    "--cluster", str(cluster if local else runtime / "configs/cluster_tb7.json"),
                    "--plane", plane, "--port", str(port), "--output", str(target),
                    "--macmon", str(runtime / "macmon")]
            if mtp_k:
                args.extend(("--mtp-k", str(mtp_k)))
            if verify_mode:
                args.extend(("--mtp-verify-mode", verify_mode))
            if audit_logits:
                args.append("--audit-logits")
            if q4_guard:
                args.append("--q4-guard")
            if disk_reserve_gib is not None:
                args.extend(("--disk-reserve-gib", str(disk_reserve_gib)))
            if rank == 0:
                args.extend(("--trials", str(trial_config)))
            if local:
                invocation = [PYTHON, "-B", *args]
            else:
                invocation = command(node, runtime, *args)
            arguments.append(invocation)
            log = stack.enter_context((output / f"{node}.stdout").open("w"))
            children.append(subprocess.Popen(invocation, stdout=log, stderr=subprocess.STDOUT))
        (output / "commands.json").write_text(json.dumps(arguments, indent=2) + "\n")
        statuses = [None] * len(children)
        try:
            while True:
                statuses = [child.poll() for child in children]
                if any(status is not None and status != 0 for status in statuses):
                    failed = True
                    break
                if all(status == 0 for status in statuses):
                    break
                sleep(0.1)
        finally:
            remotes = [node for node, child in zip(names[1:], children[1:], strict=True)
                       if child.poll() is None]
            with ThreadPoolExecutor() as workers:
                stopping = {node: workers.submit(stop_rank, node, remote_dir) for node in remotes}
                for node, future in stopping.items():
                    try:
                        future.result()
                    except (subprocess.SubprocessError, OSError) as error:
                        with (output / "cleanup_errors.log").open("a") as report:
                            report.write(f"{node} {error}\n")
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait(timeout=10)
            (output / "returncodes.json").write_text(json.dumps(dict(zip(names, statuses)), indent=2))
    for node in names[1:]:
        try:
            capture(node, remote_dir, output / node)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            failed = True
            with (output / "collection_errors.log").open("a") as report:
                report.write(f"{node} {error}\n")
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--cluster", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plane", choices=("tb4", "gige"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mtp-k", type=int, choices=range(1, 6), default=0)
    parser.add_argument("--mtp-verify-mode", choices=("batched", "serial"), default="batched")
    parser.add_argument("--audit-logits", action="store_true")
    parser.add_argument("--q4-guard", action="store_true")
    parser.add_argument("--disk-reserve-gib", type=int)
    args = parser.parse_args()
    if not run(args.cluster, args.plane, args.stages, args.trials, args.port, args.output, args.runtime,
               mtp_k=args.mtp_k, audit_logits=args.audit_logits, q4_guard=args.q4_guard,
               verify_mode=args.mtp_verify_mode, disk_reserve_gib=args.disk_reserve_gib):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
