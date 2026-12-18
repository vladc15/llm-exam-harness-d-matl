"""run_python, the one tool of H-tools (solve.py --harness tools): runs model-written code in a sandbox.

How a tool call works: the model on the gateway never runs anything and cannot reach this machine. It replies with a
structured request ("call run_python with this code"); solve.py runs the code here, in the sandbox below, and sends the
output back as the next message (docs/harness-experiments.md, section 7). So the code is written by a remote model but
runs locally, and is treated as untrusted.

Two backends, chosen with BENCH_SANDBOX (default "docker"):

docker  (recommended) a throwaway container per call from the image bench-sandbox:1 (bench/sandbox_image/Dockerfile:
        python:3.11-slim with numpy, scipy, sympy, pint). The container has no network (--network none), a read-only
        root filesystem with a small /tmp and /work in memory, no Linux capabilities, no privilege escalation, an
        unprivileged user, and limits on memory, CPU, number of processes and runtime. Nothing of the host is mounted:
        the code arrives on stdin. Needs Docker Desktop running, with WSL integration for the distro the bench runs in
        (or the docker.exe of Docker Desktop, used through WSL interop); BENCH_DOCKER overrides the docker command.
unshare no Docker needed. `unshare -rnm` gives new user, network and mount namespaces without root: no network, and
        /mnt (all Windows drives: the repo and bench/.env) and the home directory are replaced by empty tmpfs mounts,
        with only the bench-sandbox conda env mounted back. ulimit caps memory, CPU time, processes and file size.
        Weaker than a container (no seccomp filter, /etc, /usr and /tmp stay readable), but checked: bench/.env,
        ~/.ssh and /mnt/c are hidden and the network is unreachable. BENCH_SANDBOX_PYTHON overrides the interpreter.

Both: a minimal environment (no keys from the parent process), a wall-clock timeout, and output cut to OUT_MAX
characters before it goes back to the model.

Before either backend runs anything, check_code() parses the script and refuses it, without running it, if it imports
a module outside ALLOWED_MODULES (calculation only), calls a builtin that loads code or touches files (BLOCKED_NAMES),
or reaches for dunder attributes such as __subclasses__. This keeps the tool in scope and makes any attempt visible in
the answer file. It is not a security barrier by itself (a determined script can get around a static check); the
container or namespaces are.
"""
import ast
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

BACKEND = os.environ.get("BENCH_SANDBOX", "docker")
IMAGE = os.environ.get("BENCH_SANDBOX_IMAGE", "bench-sandbox:1")
DOCKER_EXE = "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"  # Docker Desktop, used through WSL interop
SANDBOX_PYTHON = os.environ.get("BENCH_SANDBOX_PYTHON", str(Path.home() / "miniforge3/envs/bench-sandbox/bin/python"))
TIMEOUT = 30            # seconds of wall-clock time per call
MEM_MB = 2048           # memory limit (docker); the unshare backend caps virtual memory at twice that
PIDS = 64               # processes and threads
FILE_MB = 64            # largest file the script may write (unshare; docker's writable dirs are 64 MB tmpfs)
OUT_MAX = 4000          # characters of output returned to the model
DAEMON_DOWN = re.compile(r"^docker: (error during connect|Cannot connect to the Docker daemon)", re.M)

# check_code(): what a calculation script may use (top-level module names; submodules such as scipy.integrate follow)
ALLOWED_MODULES = {"math", "cmath", "fractions", "decimal", "statistics", "itertools", "functools", "collections",
                   "operator", "random", "numpy", "scipy", "sympy", "mpmath", "pint"}
BLOCKED_NAMES = {"__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals", "vars",
                 "getattr", "setattr", "delattr", "__builtins__", "__loader__", "__spec__"}
ALLOWED_DUNDERS = {"__name__", "__version__", "__doc__", "__init__", "__repr__", "__str__"}


def check_code(code: str) -> str | None:
    """None if the script may run; otherwise the reason it is refused (shown to the model)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and (node.level or not node.module):
                return "relative imports are not allowed"
            for mod in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]):
                if mod.split(".")[0] not in ALLOWED_MODULES:
                    return (f"import of '{mod}' is not allowed; this tool is for calculations only "
                            f"(allowed: {', '.join(sorted(ALLOWED_MODULES))})")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"'{node.id}' is not allowed in this tool"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
            return f"attribute '{node.attr}' is not allowed in this tool"
    return None

TOOL_SPEC = {"type": "function", "function": {
    "name": "run_python",
    "description": ("Run a self-contained Python 3 script and return what it prints (stdout and stderr). numpy, scipy, "
                    "sympy and pint are installed. There is no internet and no file access; each call starts from "
                    "scratch, so define everything you need in the script and print the results you want to see."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "the Python script"}},
                   "required": ["code"]}}}


def docker_cmd() -> list[str]:
    found = shutil.which("docker")
    # Docker Desktop puts a stub named "docker" on the WSL path (/mnt/c/.../resources/bin/docker) that only prints
    # "activate the WSL integration": skip it and use docker.exe through interop until the integration is active
    if found and found.startswith("/mnt/") and not found.endswith(".exe"):
        found = None
    exe = os.environ.get("BENCH_DOCKER") or found or (DOCKER_EXE if Path(DOCKER_EXE).exists() else None)
    if not exe:
        raise RuntimeError("no docker found: start Docker Desktop and enable its WSL integration, set BENCH_DOCKER, "
                           "or use BENCH_SANDBOX=unshare (see bench/sandbox.py)")
    return [exe]


def _run_docker(code: str) -> tuple[str, int | None]:
    name = f"bench-sbx-{uuid.uuid4().hex[:12]}"
    cmd = [*docker_cmd(), "run", "--rm", "-i", "--name", name,
           "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--user", "65534:65534", "--memory", f"{MEM_MB}m", "--memory-swap", f"{MEM_MB}m", "--cpus", "1",
           "--pids-limit", str(PIDS), "--tmpfs", "/tmp:rw,size=64m", "--tmpfs", "/work:rw,size=64m",
           "-e", "MPLBACKEND=Agg", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
           IMAGE, "timeout", "-s", "KILL", str(TIMEOUT), "python", "-I", "-"]
    try:
        p = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=TIMEOUT + 30,
                           # only what the docker client needs; WSL_INTEROP lets WSL start docker.exe. These are the
                           # client's variables: the container itself gets only the -e values above
                           env={k: v for k, v in os.environ.items()
                                if k in ("PATH", "HOME", "DOCKER_HOST", "WSLENV", "WSL_INTEROP", "WSL_DISTRO_NAME")})
    except subprocess.TimeoutExpired:  # the client gave up: make sure the container goes too
        subprocess.run([*docker_cmd(), "rm", "-f", name], capture_output=True)
        return f"[killed: no result within {TIMEOUT} s]", None
    # docker itself failed (no image: 125; no daemon: a connect error, exit code 127 from docker.exe through WSL
    # interop): an infrastructure error, not the model's.
    # A daemon that was not running came back as an ordinary script error, so 40 of 56 Mistral answers saw "docker:
    # error during connect" as their script's output (2026-11-08)
    if p.returncode == 125 or (p.returncode != 0 and DAEMON_DOWN.search(p.stderr)):
        raise RuntimeError(f"docker run failed: {p.stderr.strip()[:300]} (Docker Desktop running? image built? "
                           f"docker build -t {IMAGE} bench/sandbox_image)")
    rc = -9 if p.returncode == 137 else p.returncode  # 137 = killed (timeout or memory)
    return p.stdout + (f"\n[stderr]\n{p.stderr}" if p.stderr.strip() else ""), rc


def _run_unshare(code: str) -> tuple[str, int | None]:
    with tempfile.TemporaryDirectory(prefix="bench-sandbox-") as d:
        (Path(d) / "main.py").write_text(code, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1",
               "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        envdir = str(Path(SANDBOX_PYTHON).parent.parent)
        home = str(Path.home())
        # inside the namespace: keep the env, hide /mnt and $HOME behind empty tmpfs, put the env back, then run
        script = (f"set -e; mkdir -p /tmp/bench-sandbox-env; mount --bind '{envdir}' /tmp/bench-sandbox-env; "
                  f"mount -t tmpfs none /mnt; mount -t tmpfs none '{home}'; mkdir -p '{envdir}'; "
                  f"mount --bind /tmp/bench-sandbox-env '{envdir}'; cd '{d}'; "
                  f"ulimit -v {2 * MEM_MB * 1024}; ulimit -t {TIMEOUT}; ulimit -u {PIDS}; ulimit -f {FILE_MB * 1024}; "
                  f"exec '{SANDBOX_PYTHON}' -I main.py")
        try:
            p = subprocess.run(["unshare", "-rnm", "bash", "-c", script], cwd=d, env=env, capture_output=True,
                               text=True, timeout=TIMEOUT + 5)
            return p.stdout + (f"\n[stderr]\n{p.stderr}" if p.stderr.strip() else ""), p.returncode
        except subprocess.TimeoutExpired:
            return f"[killed: no result within {TIMEOUT} s]", None


def self_test() -> None:
    """Run one known script before a tools run starts; raises if the sandbox does not work (e.g. Docker not running)."""
    r = run_python("print(6 * 7)")
    if r["returncode"] != 0 or r["output"].strip() != "42":
        raise RuntimeError(f"sandbox self-test failed ({BACKEND}): {r['output'][:300]}")


def run_python(code: str) -> dict:
    """Run `code` in the sandbox; returns output (cut to OUT_MAX), returncode (None on timeout), seconds, backend."""
    t0 = time.time()
    if BACKEND not in ("docker", "unshare"):
        raise RuntimeError(f"BENCH_SANDBOX={BACKEND!r}: use docker or unshare")
    refused = check_code(code)
    if refused:  # never run: the model gets the reason and can rewrite the script
        return {"output": f"[not run: {refused}]", "returncode": None, "seconds": round(time.time() - t0, 2),
                "backend": BACKEND, "refused": refused}
    out, rc = (_run_docker if BACKEND == "docker" else _run_unshare)(code)
    if rc is not None and rc < 0:  # killed by a signal: a CPU-time, memory or process limit
        out += f"\n[killed by the sandbox limits ({TIMEOUT} s, {MEM_MB} MB memory, {PIDS} processes)]"
    elif not out.strip():
        out = "[the script printed nothing; print() the values you need]"
    if len(out) > OUT_MAX:
        out = out[:OUT_MAX] + f"\n[output cut at {OUT_MAX} characters]"
    return {"output": out, "returncode": rc, "seconds": round(time.time() - t0, 2), "backend": BACKEND}
