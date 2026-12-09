"""Run one MBPP completion in a resource-limited local Python sandbox."""

import ast
import ctypes
import errno
import json
import os
from pathlib import Path
import re
import resource
import secrets
import subprocess
import sys
import tempfile


PYTHON = "/usr/bin/python3"
WALL_SECONDS = 5
PERMITTED_SYSCALLS = """
    read write close lseek fstat newfstatat statx getdents64 openat access faccessat faccessat2
    readlink readlinkat getcwd mmap mprotect munmap brk mremap madvise futex
    getpid gettid getuid geteuid getgid getegid getrandom clock_gettime
    rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group
    fcntl prlimit64 sched_getaffinity
""".split()
FENCED = re.compile(r"(?ms)^\s*```(?:python|py)?[ \t]*\n(.*?)^\s*```[ \t]*$")


def extract_python(text):
    match = FENCED.search(text)
    return (match[1] if match else text).strip()


def command():
    return [
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
        "--clearenv", "--cap-drop", "ALL", "--ro-bind", PYTHON, PYTHON,
        "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--dev", "/dev", "--size", str(4 * 1024 * 1024), "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--ro-bind", str(Path(__file__).resolve()), "/runner.py", PYTHON, "-I", "-S", "/runner.py", "--child",
    ]


def restrict_process():
    ceilings = {
        resource.RLIMIT_CPU: 2, resource.RLIMIT_AS: 384 * 1024 * 1024, resource.RLIMIT_CORE: 0,
        resource.RLIMIT_NOFILE: 24, resource.RLIMIT_FSIZE: 64 * 1024,
    }
    for key, ceiling in ceilings.items():
        resource.setrlimit(key, (ceiling, ceiling))
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    allow, default = 0x7FFF0000, 0x00050000 | errno.EPERM
    context = seccomp.seccomp_init(default)
    if not context:
        raise RuntimeError("seccomp_init")
    try:
        for name in PERMITTED_SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(context, allow, number, 0) != 0:
                raise RuntimeError(f"seccomp rule: {name}")
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError("seccomp_load")
    finally:
        seccomp.seccomp_release(context)


def child():
    payload = json.loads(sys.stdin.buffer.read())
    marker = payload["marker"]
    write = os.write
    try:
        restrict_process()
    except BaseException:
        write(1, f"\n{marker}:sandbox_error\n".encode())
        return
    write(1, f"\n{marker}:ready\n".encode())
    namespace = {"__name__": "candidate"}
    try:
        exec(compile(payload["setup"], "<setup>", "exec"), namespace)
        exec(compile(payload["code"], "<completion>", "exec"), namespace)
        for check in payload["checks"]:
            exec(compile(check, "<held-back-test>", "exec"), namespace)
    except AssertionError:
        verdict = "test_failure"
    except BaseException:
        verdict = "runtime_error"
    else:
        verdict = "pass"
    write(1, f"\n{marker}:{verdict}\n".encode())


def run_code(text, setup, checks):
    code = extract_python(text)
    if not code:
        return "empty"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    marker = secrets.token_hex(16)
    payload = json.dumps({"marker": marker, "setup": setup, "code": code, "checks": checks}).encode()
    with tempfile.TemporaryFile() as captured:
        try:
            process = subprocess.run(command(), input=payload, stdout=captured, stderr=captured,
                                     timeout=WALL_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return "timeout"
        captured.seek(0)
        lines = captured.read(128 * 1024).decode(errors="replace").splitlines()
    messages = [line.partition(":")[2] for line in lines if line.startswith(marker + ":")]
    if "ready" not in messages:
        return "sandbox_error"
    if process.returncode != 0 or len(messages) != 2:
        return "runtime_error"
    result = messages[-1]
    return result if result in {"pass", "test_failure", "runtime_error"} else "sandbox_error"


def preflight(workspace):
    with tempfile.NamedTemporaryFile(dir=workspace) as sentinel:
        code = f"""import os, socket
assert not os.path.exists({sentinel.name!r})
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise AssertionError("socket permitted")
try:
    os.fork()
except PermissionError:
    pass
else:
    raise AssertionError("fork permitted")
import math, collections
def square(n):
    return math.prod([n, n])
"""
        checks = (
            (code, "assert square(7) == 49", {"pass"}),
            (code, "assert square(7) == -1", {"test_failure"}),
            ("raise SystemExit(0)", "raise AssertionError", {"runtime_error"}),
            ("while True: pass", "assert False", {"runtime_error", "timeout"}),
        )
        for program, check, expected in checks:
            verdict = run_code(program, "", [check])
            if verdict not in expected:
                raise RuntimeError(f"Sandbox preflight expected {expected}, got {verdict}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        child()
    elif sys.argv[1:] == ["--preflight"]:
        preflight(Path.cwd())
        print("Sandbox preflight passed")
    else:
        raise SystemExit("Use --preflight")
