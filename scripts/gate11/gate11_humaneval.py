"""Evaluate HumanEval completions in a deny-by-default macOS subprocess sandbox."""
import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PYTHON = Path(sys.executable).resolve()
HOME = PYTHON.parent.parent
PROFILE = f"""
(version 1)
(deny default)
(allow file-read-metadata)
(allow file-read* (subpath "{HOME}") (subpath "/System/Library")
                  (subpath "/usr/lib") (subpath "/usr/share/locale") (literal "/dev/null"))
(allow file-map-executable (subpath "{HOME}") (subpath "/System/Library") (subpath "/usr/lib"))
(allow sysctl-read)
"""
LAUNCHER = """
import ctypes
import resource
import sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
sb = ctypes.CDLL(None).sandbox_init
sb.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
sb.restype = ctypes.c_int
error = ctypes.c_char_p()
if sb(sys.argv[1].encode(), 0, ctypes.byref(error)):
    raise RuntimeError(error.value)
exec(compile(sys.stdin.read(), "<sandbox>", "exec"), {})
"""


def sandbox(code):
    cmd = [str(PYTHON), "-I", "-S", "-B", "-c", LAUNCHER, PROFILE]
    with tempfile.TemporaryFile() as out:
        try:
            child = subprocess.run(cmd, input=code.encode(),
                                   stdout=out, stderr=out, timeout=4, env={"PATH": "/usr/bin:/bin"})
        except subprocess.TimeoutExpired:
            return "timeout", ""
        out.seek(0)
        return child.returncode, out.read(65536).decode("utf-8", "replace")


def selfcheck():
    canary_path = str(Path(__file__).resolve().parents[2] / "pyproject.toml")
    blocked = f"""
import errno, os, socket
checks = (
    (lambda: open({canary_path!r})),
    (lambda: open('/tmp/g11-sandbox-denial-probe', 'w')),
    (lambda: socket.create_connection(('127.0.0.1', 1), timeout=.1)),
    (lambda: os.fork()),
    (lambda: os.execv('/usr/bin/true', ['true'])),
)
for i, fn in enumerate(checks):
    try:
        fn()
    except OSError as exc:
        allowed = (errno.EACCES, errno.EPERM, errno.EAGAIN) if i == 3 else (errno.EACCES, errno.EPERM)
        assert exc.errno in allowed, exc
    else:
        raise AssertionError('sandbox granted an unexpected permission')
"""
    code, output = sandbox(blocked)
    if code != 0:
        raise RuntimeError(f"HumanEval sandbox self-test {code}: {output}")
    code, output = sandbox("from typing import List\nimport math, itertools, decimal, random\nassert math.factorial(3) == 6")
    if code != 0:
        raise RuntimeError(f"HumanEval sandbox positive control {code}: {output}")
    return {"profile": PROFILE, "isolated_python": str(PYTHON), "wall_timeout_s": 4,
            "cpu_s": 2, "canaries": ["protected read", "filesystem write", "network", "fork", "system exec", "positive control"]}


STOP = re.compile(r"(?m)^(?:def |class |if |#|print\(|```|<\|)")


def evaluate(prompt, completion, eos):
    # HumanEval's completion format ends at the next top-level unit.
    ending = STOP.search(completion)
    body = completion[:ending.start()] if ending else completion
    source = prompt["text"] + body
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"status": "syntax_error", "reason": exc.msg, "bounded": ending is not None or eos,
                "completion": body}
    function = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == prompt["entry_point"]), None)
    if function is None or not any(not isinstance(s, ast.Expr) or not isinstance(s.value, ast.Constant) for s in function.body):
        return {"status": "no_function_body", "bounded": ending is not None or eos, "completion": body}
    payload = "test_source = " + repr(source + "\n\n" + prompt["test"] + f'\ncheck({prompt["entry_point"]})')
    code, output = sandbox(payload + "\nexec(compile(test_source, '<humaneval>', 'exec'), {})")
    return {"status": "pass" if code == 0 else "timeout" if code == "timeout" else "functional_failure",
            "bounded": ending is not None or eos, "completion": body, "return_code": code,
            "diagnostic": output[-1000:] if code != 0 else None}


if __name__ == "__main__":
    print(selfcheck())
