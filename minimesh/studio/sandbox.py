"""Coordinator-only session directories and Darwin Seatbelt Python workers."""
import base64
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .agent import MAX_FILE, safe_image
from .engine import Busy

ROOT = Path("/tmp/minimesh_studio_sessions")
TTL = 30 * 60
MAX_SESSIONS = 8


def session_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("invalid session_id")
    return value


def images(work):
    result = {}
    for parent, _, names in os.walk(work, followlinks=False):
        for name in names:
            p = Path(parent, name)
            if p.suffix.lower() not in (".svg", ".png"):
                continue
            st = p.lstat()
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= MAX_FILE:
                result[p] = (st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size)
    return result


class Worker:
    def __init__(self, directory):
        self.resources = ExitStack()
        self.work = directory / "work"
        exe = Path(sys.executable).resolve()
        packages = Path(sysconfig.get_path("purelib")).resolve()
        # Only library files for the optional numerical stack are readable.
        readable = [Path(sys.base_prefix).resolve(), directory / "uploads", self.work,
                    *packages.glob("numpy*")]
        quote = lambda path: json.dumps(str(path))
        reads = " ".join(f"(subpath {quote(p)})" for p in readable)
        profile = f"""(version 1)(deny default)(import "dyld-support.sb")
(allow signal (target self))(allow process-exec (literal {quote(exe)}))
(allow sysctl-read)(allow file-read-metadata)
(allow file-read* {reads} (literal {quote(packages)}) (subpath "/System/Library") (subpath "/usr/lib")
 (literal "/dev/null") (literal "/dev/urandom"))
(allow file-write* (subpath {quote(self.work)}))
(deny file-write-unlink (literal {quote(self.work)}))"""
        prelude = Path(__file__).with_name("python_tool.py").read_text()
        try:
            parent, child = socket.socketpair()
            self.channel = self.resources.enter_context(parent)
            with child:
                self.out, self.err = [self.resources.enter_context(tempfile.TemporaryFile(dir=directory)) for _ in range(2)]
                self.proc = subprocess.Popen(
                    ["/usr/bin/sandbox-exec", "-p", profile, str(exe), "-ISBu", "-c", prelude,
                     str(child.fileno()), str(packages), str(self.work)], pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL, stdout=self.out, stderr=self.err, cwd=self.work,
                    env={"HOME": str(self.work), "TMPDIR": str(self.work), "PATH": "", "LC_ALL": "C",
                         "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
                    start_new_session=True)
                (directory / ".worker").write_text(str(self.proc.pid))
        except BaseException:
            self.resources.close()
            raise

    def close(self):
        self.proc.kill()
        self.proc.wait()
        self.resources.close()

    def execute(self, code, timeout, check_client):
        before = images(self.work)
        for stream in (self.out, self.err):
            stream.seek(0)
            stream.truncate()
        end = time.monotonic() + min(timeout, 10)
        self.proc.send_signal(signal.SIGCONT)
        self.channel.settimeout(max(.001, end - time.monotonic()))
        self.channel.sendall(json.dumps(code).encode() + b"\n")
        while True:
            if check_client:
                check_client()
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError("10 s execution deadline")
            self.channel.settimeout(min(.15, left))
            try:
                status = self.channel.recv(1)
                break
            except socket.timeout:
                rss = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(self.proc.pid)],
                                     capture_output=True, text=True).stdout.strip()
                if rss.isdigit() and int(rss) > 256 * 1024:
                    raise RuntimeError("worker memory limit exceeded")
        if status not in (b"0", b"1"):
            raise RuntimeError("Python worker exited")
        # Park background Python threads as well as the command loop between calls.
        self.proc.send_signal(signal.SIGSTOP)
        _, wait_status = os.waitpid(self.proc.pid, os.WUNTRACED)
        if not os.WIFSTOPPED(wait_status):
            raise RuntimeError("Python worker exited")
        def capture(stream, limit):
            data = os.pread(stream.fileno(), limit + 1, 0)
            return data[:limit].decode(errors="replace") + ("\n[truncated]" if len(data) > limit else "")
        result = dict(stdout=capture(self.out, 16384), stderr=capture(self.err, 8192),
                      returncode=int(status), timed_out=False)
        artifacts = []
        for path, stamp in sorted(images(self.work).items()):
            if before.get(path) == stamp:
                continue
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
                st = os.fstat(stream.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_FILE:
                    continue
                data = stream.read(MAX_FILE + 1)
            mime = safe_image(data)
            if mime:
                artifacts.append(dict(name=str(path.relative_to(self.work)),
                                      image=f"data:{mime};base64," + base64.b64encode(data).decode()))
                if len(artifacts) == 8:
                    break
        if artifacts:
            result.update(image=artifacts[0]["image"], artifacts=artifacts)
        return result


class Session:
    def __init__(self, root, sid):
        self.path = root / sid
        self.path.mkdir(mode=0o700)
        self.owner = (self.path / ".owner").open("x")
        fcntl.flock(self.owner, fcntl.LOCK_EX)
        self.owner.write(str(os.getpid()))
        self.owner.flush()
        self.uploads = self.path / "uploads"
        self.uploads.mkdir(mode=0o700)
        (self.path / "work").mkdir(mode=0o700)
        self.lock = threading.RLock()
        self.pins = 0
        self.used = time.monotonic()
        self.worker = self.replay = None
        self.files = {}

    def python(self, code, *, timeout=10, check_client=None):
        if not isinstance(code, str) or len(code.encode()) > 16384:
            raise ValueError("Python code exceeds 16 KiB")
        with self.lock:
            if self.worker is None:
                self.worker = Worker(self.path)
            try:
                return self.worker.execute(code, timeout, check_client)
            except ConnectionAbortedError:
                self.worker.close()
                self.worker = None
                raise
            except (OSError, RuntimeError) as exc:
                self.worker.close()
                self.worker = Worker(self.path)
                return dict(error=f"{exc}. Sandbox reset; variables were cleared.", timed_out=isinstance(exc, TimeoutError),
                            returncode=-1, stdout="", stderr="")

    def close(self):
        if self.worker:
            self.worker.close()
        try:
            shutil.rmtree(self.path)
        finally:
            self.owner.close()


class Sessions:
    def __init__(self, root=ROOT, ttl=TTL, capacity=MAX_SESSIONS):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise RuntimeError("session root must be a private, owned directory")
        self.root, self.ttl, self.capacity = root.resolve(), ttl, capacity
        self.items = {}
        self.clean_orphans()
        self.guard = threading.Condition()
        self.stop = threading.Event()
        self.reaper = threading.Thread(target=self._reap, daemon=True)
        self.reaper.start()

    def clean_orphans(self):
        # A crashed gateway can leave a parked interpreter. Only reclaim directories
        # bearing our marker whose owner has released its advisory lock.
        for path in self.root.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            try:
                with (path / ".owner").open("r") as owner:
                    if not owner.read(32).isdigit():
                        continue
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    marker = path / ".worker"
                    if marker.is_file():
                        pid = int(marker.read_text())
                        info = subprocess.run(["/bin/ps", "-ww", "-p", str(pid), "-o", "ppid=,command="],
                                              capture_output=True, text=True).stdout.strip()
                        fields = info.split(None, 1)
                        if len(fields) == 2 and fields[0] == "1" and fields[1].endswith(" " + str(path/"work")):
                            try:
                                os.kill(pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                    shutil.rmtree(path)
            except (FileNotFoundError, BlockingIOError):
                continue

    def _reap(self):
        while not self.stop.wait(min(30, self.ttl)):
            with self.guard:
                for sid, session in list(self.items.items()):
                    if not session.pins and time.monotonic() - session.used >= self.ttl:
                        self.items.pop(sid).close()

    @contextmanager
    def lease(self, sid, *, create=True):
        session_id(sid)
        with self.guard:
            if self.stop.is_set():
                raise Busy("session manager is closing")
            if sid not in self.items:
                if not create:
                    raise FileNotFoundError(sid)
                if len(self.items) >= self.capacity:
                    idle = [(s.used, key) for key, s in self.items.items() if not s.pins]
                    if not idle:
                        raise Busy("all sandbox sessions are in use")
                    self.items.pop(min(idle)[1]).close()
                self.items[sid] = Session(self.root, sid)
            session = self.items[sid]
            session.pins += 1
        try:
            with session.lock:
                yield session
        finally:
            with self.guard:
                session.pins -= 1
                session.used = time.monotonic()
                self.guard.notify_all()

    def ephemeral_python(self, code, **kwargs):
        session = Session(self.root, uuid.uuid4().hex)
        try:
            return session.python(code, **kwargs)
        finally:
            session.close()

    def reset(self, sid):
        session_id(sid)
        with self.guard:
            self.guard.wait_for(lambda: sid not in self.items or not self.items[sid].pins)
            session = self.items.pop(sid, None)
            if session:
                session.close()

    def close(self):
        self.stop.set()
        self.reaper.join()
        with self.guard:
            for sid in list(self.items):
                self.reset(sid)
