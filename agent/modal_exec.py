"""Runs GPU jobs in Modal Sandboxes: one fresh sandbox per job, on an L4 (Ada, sm_89, like the RTX 4090).

The machine that holds the hidden-shape seed (the one running the MCP server) never ships the seed:
it ships a job (the kernel source, the cases to run, flags) and gets back a JSON result. Inside the
sandbox, agent/remote.py runs as root and executes the kernel as the unprivileged user sbx through
agent/sandbox.py, so the in-sandbox isolation (uid, seccomp, rlimits, fresh work directory) still
applies on top of the sandbox's own:

  network     block_network=True: no outbound or inbound connections for anything in the sandbox
  limits      3 CPU cores, 16 GiB memory, a wall-time timeout per sandbox, one L4
  files       the repo's agent/, src/ and tools/ directories are mounted at /opt/sbx at start-up;
              the kernel file under test is written into a per-job work directory, and is the only
              file a job changes; nothing persists between sandboxes

Usage records (seconds and estimated dollars per sandbox, from the published rates) go to
$STRIDE_MODAL_LOG so a run can stop before a spending limit.
"""
from __future__ import annotations

import json
import os
import time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_NAME = "stride-kernel-agent"
GPU = "L4"
CPU = 3.0
MEMORY_MIB = 16384
# published rates for sandboxes, $/hour (modal billing rates, 2026-11-29)
RATE = {"gpu": 0.80, "cpu_core": 0.1419, "mem_gib": 0.024}
HOURLY = RATE["gpu"] + CPU * RATE["cpu_core"] + MEMORY_MIB / 1024 * RATE["mem_gib"]
LOG = os.environ.get("STRIDE_MODAL_LOG", os.path.join(ROOT, ".private", "modal_usage.jsonl"))
MARK = "@@RESULT@@"
CREATE_TRIES = int(os.environ.get("STRIDE_MODAL_TRIES", "4"))

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("procps", "findutils", "cuda-nsight-compute-12-8")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy==2.1.2", "psutil==7.1.0")
    .run_commands(
        "useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin sbx",
        "mkdir -p /srv/sbxwork /srv/sbxcache /srv/sessions /root/verifier_state /root/build-shim",
        "chmod 711 /srv/sbxwork /srv/sbxcache && chmod 700 /root /srv/sessions",
        "ln -sf $(ls -d /opt/nvidia/nsight-compute/*/ncu | head -1) /usr/local/bin/ncu || true",
    )
    .env({"PYTHONPATH": "/opt/sbx", "SBX_ROOT": "/opt/sbx", "SBX_RSS_BYTES": str(10 << 30), "STRIDE_SHIM": "/root/build-shim/libstride_shim.so", "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
          "TORCHINDUCTOR_CACHE_DIR": "/root/inductor", "TRITON_CACHE_DIR": "/root/triton"})
)
REPO_DIRS = ("agent", "src", "tools")


def repo_volume(commit: str | None = None):
    """The repo's agent/, src/ and tools/ at `commit` (default HEAD), in a volume of their own, mounted
    read-only at /opt/sbx: nothing in the sandbox, root included, can change the code it runs."""
    import subprocess
    import tarfile
    import tempfile
    commit = commit or subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", *REPO_DIRS], capture_output=True, text=True).stdout.strip()
    name = f"stride-repo-{commit[:12]}" + ("-dirty" if dirty else "")
    vol = modal.Volume.from_name(name, create_if_missing=True)
    if dirty or not any(e.path == "COMMIT" for e in vol.listdir("/")):
        with tempfile.TemporaryDirectory() as tmp:
            if dirty:  # development only: upload the working tree, marked dirty
                src_root = ROOT
            else:
                arch = os.path.join(tmp, "a.tar")
                subprocess.run(["git", "-C", ROOT, "archive", "-o", arch, commit, *REPO_DIRS], check=True)
                src_root = os.path.join(tmp, "tree")
                os.makedirs(src_root)
                with tarfile.open(arch) as t:
                    t.extractall(src_root)
            with open(os.path.join(tmp, "COMMIT"), "w") as f:
                f.write(commit + (" dirty\n" if dirty else "\n"))
            with vol.batch_upload(force=True) as up:
                for d in REPO_DIRS:
                    up.put_directory(os.path.join(src_root, d), "/" + d)
                up.put_file(os.path.join(tmp, "COMMIT"), "/COMMIT")
    return vol, commit + ("-dirty" if dirty else "")


def _log(rec):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spent_estimate() -> float:
    """Dollars of sandbox time logged locally (an estimate from the published rates)."""
    if not os.path.exists(LOG):
        return 0.0
    return sum(json.loads(x).get("dollars", 0.0) for x in open(LOG))


def run_job(kind: str, payload: dict, timeout: int = 900, label: str = "") -> dict:
    """Run agent.remote <kind> in a fresh L4 sandbox with `payload` on stdin; return its JSON result."""
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    t0 = time.time()
    sb = None
    for attempt in range(CREATE_TRIES):
        try:
            sb = modal.Sandbox.create(app=app, image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=timeout,
                                      block_network=True, workdir="/srv", volumes={"/opt/sbx": repo_volume()[0].read_only()})
            break
        except modal.exception.ResourceExhaustedError:  # no L4 free right now: nothing is billed, try again
            _log({"kind": kind, "label": label, "no_capacity": True, "dollars": 0.0, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            if attempt + 1 == CREATE_TRIES:
                return {"ok": False, "error": "no L4 capacity available in the sandbox service; nothing ran", "no_capacity": True}
            time.sleep(30 * (attempt + 1))
    t_up = time.time() - t0
    out_text, err_text, rc = "", "", None
    try:
        p = sb.exec("python", "-s", "-m", "agent.remote", kind, timeout=timeout)
        p.stdin.write(json.dumps(payload).encode())
        p.stdin.write_eof()
        p.stdin.drain()
        out_text = p.stdout.read()
        err_text = p.stderr.read()
        rc = p.wait()
    finally:
        sb.terminate()
        wall = time.time() - t0
        _log({"kind": kind, "label": label, "seconds": round(wall, 1), "startup_s": round(t_up, 1),
              "dollars": round(wall / 3600 * HOURLY, 5), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    for line in reversed(out_text.splitlines()):
        if line.startswith(MARK):
            res = json.loads(line[len(MARK):])
            res.setdefault("_modal", {})["sandbox_s"] = round(wall, 1)
            return res
    return {"ok": False, "error": f"remote job {kind} returned no result (exit {rc})", "stderr": err_text[-4000:],
            "stdout": out_text[-2000:]}


class Box:
    """One sandbox kept for a whole episode, so the GPU is scheduled once rather than per tool call.

    Each job still runs as its own process, and the kernel inside it as the unprivileged user in a fresh
    work directory that is deleted afterwards along with every process and temp file that user left
    (agent/sandbox.py), so nothing a kernel writes during one call is there for the next. The planned
    cases for a check reach this sandbox; the seed does not.
    """

    def __init__(self, label: str = "", timeout: int = 1800, attach: str | None = None):
        """attach: the id of a sandbox someone else created and will close (a run-wide sandbox)."""
        self.label, self.timeout = label, timeout
        self.sb, self.t0, self.owned = None, None, attach is None
        if attach:
            self.sb = modal.Sandbox.from_id(attach)

    def _start(self):
        app = modal.App.lookup(APP_NAME, create_if_missing=True)
        for attempt in range(CREATE_TRIES):
            try:
                self.t0 = time.time()
                vol, self.commit = repo_volume()
                self.sb = modal.Sandbox.create(app=app, image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=self.timeout,
                                               block_network=True, workdir="/srv", volumes={"/opt/sbx": vol.read_only()})
                self.startup_s = time.time() - self.t0
                return
            except modal.exception.ResourceExhaustedError:
                _log({"kind": "box", "label": self.label, "no_capacity": True, "dollars": 0.0, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                if attempt + 1 == CREATE_TRIES:
                    raise
                time.sleep(30 * (attempt + 1))

    def running_dollars(self) -> float:
        return 0.0 if (self.t0 is None or not self.owned) else (time.time() - self.t0) / 3600 * HOURLY

    @property
    def id(self):
        return self.sb.object_id if self.sb is not None else None

    def job(self, kind: str, payload: dict, timeout: int = 900) -> dict:
        if self.sb is None or self.sb.poll() is not None:
            if not self.owned:
                return {"ok": False, "error": "the run's sandbox is no longer running"}
            if self.sb is not None:
                self.close()
            try:
                self._start()
            except modal.exception.ResourceExhaustedError:
                return {"ok": False, "error": "no L4 capacity available in the sandbox service; nothing ran", "no_capacity": True}
        p = self.sb.exec("python", "-s", "-m", "agent.remote", kind, timeout=timeout)
        p.stdin.write(json.dumps(payload).encode())
        p.stdin.write_eof()
        p.stdin.drain()
        out_text, err_text, rc = p.stdout.read(), p.stderr.read(), p.wait()
        for line in reversed(out_text.splitlines()):
            if line.startswith(MARK):
                return json.loads(line[len(MARK):])
        return {"ok": False, "error": f"remote job {kind} returned no result (exit {rc})", "stderr": err_text[-4000:]}

    def close(self):
        if self.sb is None or not self.owned:
            return
        try:
            self.sb.terminate()
        finally:
            wall = time.time() - self.t0
            _log({"kind": "box", "label": self.label, "seconds": round(wall, 1), "startup_s": round(getattr(self, "startup_s", 0), 1),
                  "dollars": round(wall / 3600 * HOURLY, 5), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            self.sb, self.t0 = None, None
