"""Run untrusted kernel code in a sandbox.

The GPU host is itself a container: Docker cannot run inside it and namespaces are refused
(unshare fails with EPERM, no CAP_SYS_ADMIN), so the isolation is assembled from what an
unprivileged process can still be given:

  user        a dedicated uid (sbx) that cannot read /root, where the hidden-shape seed and the
              verifier's state live; GPU device nodes are world-accessible, so the GPU still works
  network     a seccomp filter (sandbox_exec.py) refuses socket() for every family but AF_UNIX,
              and io_uring, ptrace, process_vm_*, bpf, perf_event_open
  files       the repo copy under /opt/sbx is root-owned and read-only; the kernel file under test
              is written only by the agent's write tool; the process may write to a fresh work
              directory, which is deleted afterwards, along with anything sbx left in /tmp or /dev/shm
  limits      CPU seconds, open files, processes, file size (rlimits), a fixed CPU set, and a
              watchdog that kills the process group past the wall-time or resident-memory limit
  processes   every sbx process is killed when a call ends, so nothing survives between calls

GPU memory is not limited; a kernel that exhausts it only fails its own run.
"""
from __future__ import annotations

import json
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

SBX_USER = "sbx"
SBX_ROOT = os.environ.get("SBX_ROOT", "/opt/sbx")  # read-only copy of the repo
WORK_ROOT = os.environ.get("SBX_WORK", "/srv/sbxwork")
EXEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_exec.py")


def _default_cpus():
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    return allowed[-6:] if len(allowed) > 6 else allowed


@dataclass
class Limits:
    wall_s: float = 300.0
    cpu_s: int = 600
    rss_bytes: int = int(os.environ.get("SBX_RSS_BYTES", 24 << 30))
    nofile: int = 1024
    nproc: int = 1024
    fsize: int = 2 << 30
    cpus: list = field(default_factory=_default_cpus)


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str
    wall_s: float
    killed: str | None  # "wall" | "rss" | None
    workdir_files: dict


def _sbx_ids():
    pw = pwd.getpwnam(SBX_USER)
    return pw.pw_uid, pw.pw_gid


def _rss_of_group(pgid: int) -> int:
    total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.getpgid(int(pid)) != pgid:
                continue
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        break
        except (ProcessLookupError, FileNotFoundError, PermissionError, OSError):
            continue
    return total


def cleanup_sbx():
    """Kill every sandbox process and delete what the sandbox user left in shared temp dirs."""
    uid, _ = _sbx_ids()
    subprocess.run(["pkill", "-KILL", "-u", str(uid)], check=False)
    for d in ("/tmp", "/dev/shm", "/var/tmp"):
        subprocess.run(["find", d, "-mindepth", "1", "-user", str(uid), "-delete"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(argv: list[str], *, files: dict[str, bytes] | None = None, readable: dict[str, str] | None = None,
        limits: Limits | None = None, stdin: str | None = None, keep: tuple = (), env_extra: dict | None = None,
        persist_dir: str | None = None, allow_inet: bool = False) -> Result:
    """Run argv as the sandbox user in a fresh work directory.

    files:     written into the work directory (owned by root, readable by sbx) before the run
    keep:      names of files the run produces that are read back into Result.workdir_files
    persist_dir: a per-session cache directory (Triton/CUDA caches) reused across agent-facing
               calls; the verifier never passes one, so check() always starts cold and leaves nothing
    """
    limits = limits or Limits()
    uid, gid = _sbx_ids()
    os.makedirs(WORK_ROOT, exist_ok=True)
    os.chmod(WORK_ROOT, 0o711)
    work = tempfile.mkdtemp(prefix="w", dir=WORK_ROOT)
    out_dir = os.path.join(work, "out")
    os.makedirs(out_dir)
    os.chown(work, 0, gid)
    os.chmod(work, 0o750)
    os.chown(out_dir, uid, gid)
    os.chmod(out_dir, 0o700)
    for name, data in (files or {}).items():
        path = os.path.join(work, name)
        with open(path, "wb") as f:
            f.write(data)
        os.chown(path, 0, gid)
        os.chmod(path, 0o640)
    cache = persist_dir or os.path.join(out_dir, "cache")
    os.makedirs(cache, exist_ok=True)
    if persist_dir:
        subprocess.run(["chown", "-R", f"{uid}:{gid}", cache], check=False)
    else:
        os.chown(cache, uid, gid)
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": out_dir,
        "TMPDIR": out_dir,
        "PYTHONPATH": SBX_ROOT,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "TRITON_CACHE_DIR": os.path.join(cache, "triton"),
        "CUDA_CACHE_PATH": os.path.join(cache, "nv"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(cache, "inductor"),
        "OMP_NUM_THREADS": str(len(limits.cpus)),
        "CUDA_MODULE_LOADING": "LAZY",
        "SBX_WORK": work,
        "SBX_OUT": out_dir,
        "LANG": "C.UTF-8",
    }
    env.update(env_extra or {})
    argv = [a.replace("{OUT}", out_dir) for a in argv]
    cfg = {"cwd": work, "uid": uid, "gid": gid, "env": env, "cpus": limits.cpus, "allow_inet": allow_inet,
           "limits": {"cpu_s": limits.cpu_s, "nofile": limits.nofile, "nproc": limits.nproc, "fsize": limits.fsize}}
    cmd = [sys.executable, "-I", EXEC, json.dumps(cfg), "--"] + argv
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    killed = {"why": None}

    def watchdog():
        while proc.poll() is None:
            time.sleep(0.25)
            try:
                pgid = os.getpgid(proc.pid)
            except ProcessLookupError:
                return
            if time.time() - t0 > limits.wall_s:
                killed["why"] = "wall"
            elif _rss_of_group(pgid) > limits.rss_bytes:
                killed["why"] = "rss"
            if killed["why"]:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return

    th = threading.Thread(target=watchdog, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(input=stdin)
    finally:
        th.join(timeout=2)
    wall = time.time() - t0
    got = {}
    for name in keep:
        path = os.path.join(out_dir, name)
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, "rb") as f:
                got[name] = f.read()
    res = Result(proc.returncode, out, err, wall, killed["why"], got)
    res.out_dir = out_dir  # valid until release()
    res._work = work
    return res


def release(res: Result):
    shutil.rmtree(getattr(res, "_work", ""), ignore_errors=True)
    cleanup_sbx()


def read_out(res: Result, name: str, max_bytes: int = 4 << 30) -> bytes | None:
    """Read a file the sandboxed process wrote into its out directory (no symlinks, size-capped)."""
    path = os.path.join(res.out_dir, name)
    if not os.path.isfile(path) or os.path.islink(path):
        return None
    if os.path.getsize(path) > max_bytes:
        return None
    with open(path, "rb") as f:
        return f.read()
