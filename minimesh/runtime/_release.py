"""Package checksums and the stdlib-only bootstrap sent to an SSH worker."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import tempfile
import zipfile


def package_sources(root):
    return {p.relative_to(root.parent).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*.py"))}


def source_digest(files):
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(hashlib.sha256(files[name]).digest())
    return digest.hexdigest()


def package_fingerprint():
    """SHA-256 over every shipped Python module's path and content."""
    return source_digest(package_sources(Path(__file__).resolve().parents[1]))


def pack(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def bootstrap(expected):
    """Cache verified source in a dedicated release directory and run one worker."""
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("invalid release digest")
    directory = Path.home() / ".cache/minimesh/releases"
    directory.mkdir(parents=True, exist_ok=True)
    release = directory / expected

    def matches(path):
        return (path / "minimesh").is_dir() and source_digest(package_sources(path / "minimesh")) == expected

    # This temporary directory also serves as a private fallback if an existing
    # release has been altered. A user's checkout is never a sync destination.
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=directory) as tmp:
        if not matches(release):
            print(json.dumps({"type": "need_code"}), flush=True)
            message = json.loads(sys.stdin.readline())
            if message.get("type") != "code":
                raise ValueError("expected a code bundle")
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(message["archive"], validate=True))) as archive:
                files = {}
                for member in archive.infolist():
                    name = PurePosixPath(member.filename)
                    if (not name.parts or name.parts[0] != "minimesh" or ".." in name.parts
                            or name.suffix != ".py" or name.as_posix() in files):
                        raise ValueError("invalid MiniMesh source member")
                    files[name.as_posix()] = archive.read(member)
            if source_digest(files) != expected:
                raise ValueError("MiniMesh source checksum mismatch")
            staged = Path(tmp) / "release"
            for name, content in files.items():
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            if not release.exists():
                try:
                    staged.rename(release)
                except OSError:
                    if not release.exists():
                        raise
            if not matches(release):
                release = staged
        connection = os.environ.get("SSH_CONNECTION", "").split()
        print(json.dumps({"type": "code_ready", "sha256": expected,
                          "server_ip": connection[2] if len(connection) == 4 else None}), flush=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONSAFEPATH", None)
        def interrupt(signum, frame):
            raise SystemExit(128 + signum)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupt)
        worker = subprocess.Popen([sys.executable, "-B", "-u", "-m", "minimesh.runtime.worker", "--stdio"],
                                  cwd=release, env=env)
        try:
            code = worker.wait()
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        raise SystemExit(code)


if __name__ == "__main__":
    bootstrap(sys.argv[1])
