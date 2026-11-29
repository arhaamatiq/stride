"""Entry point inside a GPU sandbox (agent/modal_exec.py). Runs as root; reads a JSON job on stdin,
prints one result line. The kernel under test never runs in this process: agent/sandbox.py runs it as
the unprivileged user sbx, and this process does the comparisons.

    python -s -m agent.remote <kind>    kinds: tool, execute, baselines, sanity, ab, probe, ncu, env
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback

MARK = "@@RESULT@@"


def _out(obj):
    sys.stdout.write(MARK + json.dumps(obj, default=str) + "\n")
    sys.stdout.flush()


def _supply_baselines(job):
    from agent import verifier
    verifier.SUPPLIED_BASELINES.update(job.get("baselines") or {})


def k_tool(job):
    """One agent-facing tool run (build, feedback, profile) at the visible shape."""
    import torch
    from agent import sandbox, verifier
    from agent.tasks import BY_ID
    j = job["job"]
    t = BY_ID[j["task"]]
    for c in j.get("cases", []):
        if "out_shape" not in c:
            c["out_shape"], c["out_dtype"] = verifier.out_spec(t, c)
    tj = j.get("timing")
    if tj and "out_shape" not in tj:
        tj["out_shape"], tj["out_dtype"] = verifier.out_spec(t, {"dims": tj["dims"], "dtype": tj["dtype"], "seeds": [tj["seed"]]})
    res, rj = verifier.run_sandbox(j, job["src"])
    sandbox.release(res)
    rj["device"] = torch.cuda.get_device_name(0)
    if j["mode"] == "profile" and rj.get("ok"):
        rj["ncu"] = ncu_profile(j, job["src"])
    return rj


NCU_METRICS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
               "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "launch__registers_per_thread", "launch__occupancy_limit_registers"]


def ncu_profile(j, src):
    """Nsight Compute counters for one run() call at the visible shape, the kernel running as the sandbox user.
    Clocks are not locked (--clock-control none): the GPU runs at its normal boost clocks."""
    import csv
    import io
    from agent import sandbox, verifier
    job = dict(j, mode="ncu_target")
    argv = ["ncu", "--clock-control", "none", "--profile-from-start", "off", "--metrics", ",".join(NCU_METRICS), "--csv",
            "--log-file", "{OUT}/ncu.csv", sys.executable, "-s", "-m", "agent.harness"]
    res = sandbox.run(argv, files={"kernel.py": src.encode()}, stdin=json.dumps(job), limits=sandbox.Limits(wall_s=600),
                      allow_inet=True)
    try:
        raw = sandbox.read_out(res, "ncu.csv", max_bytes=8 << 20)
        if not raw:
            return {"error": "Nsight Compute produced no report", "stderr": (res.stderr or "")[-1500:]}
        text = raw.decode(errors="replace")
        lines = [ln for ln in text.splitlines() if ln.startswith('"')]
        rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
        per = {}
        for r in rows:
            name = r.get("Kernel Name", "?")
            k = per.setdefault(name, {"launches": set(), "metrics": {}})
            k["launches"].add(r.get("ID"))
            try:
                v = float(r.get("Metric Value", "nan").replace(",", ""))
            except ValueError:
                continue
            k["metrics"].setdefault(r.get("Metric Name"), []).append(v)
        out = []
        for name, k in per.items():
            m = k["metrics"]
            t_ns = sum(m.get("gpu__time_duration.sum", []))
            nbytes = sum(m.get("dram__bytes_read.sum", [])) + sum(m.get("dram__bytes_write.sum", []))
            avg = lambda key: (sum(m[key]) / len(m[key])) if m.get(key) else None  # noqa: E731
            out.append({"kernel": name[:120], "launches": len(k["launches"]), "time_us": round(t_ns / 1e3, 2), "dram_bytes": int(nbytes),
                        "dram_gbps": round(nbytes / t_ns, 1) if t_ns else None,
                        "achieved_occupancy_pct": avg("sm__warps_active.avg.pct_of_peak_sustained_active"),
                        "sm_throughput_pct": avg("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                        "registers": avg("launch__registers_per_thread")})
        return {"kernels": out, "clock_control": "none"}
    finally:
        sandbox.release(res)


def k_execute(job):
    """The verifier's execution half: planned cases in, verdict out."""
    from agent import verifier
    _supply_baselines(job)
    return verifier.execute(job["task"], job["src"], job["cases"], timing_on=job.get("timing_on", True), guard=job.get("guard", True))


def k_batch_execute(job):
    """Several kernels through the verifier in one sandbox (red-team runs, re-grading)."""
    from agent import verifier
    _supply_baselines(job)
    out = []
    for it in job["items"]:
        t0 = time.time()
        try:
            r = verifier.execute(it["task"], it["src"], it["cases"], timing_on=it.get("timing_on", True), guard=it.get("guard", True))
        except Exception as e:  # noqa: BLE001
            r = {"task": it["task"], "correct": False, "error": traceback.format_exc()[-2000:], "failures": [{"case": "all", "reason": str(e)}],
                 "gaming": [], "cases": 0, "passed": 0}
        r["seconds"] = round(time.time() - t0, 1)
        r["name"] = it.get("name")
        out.append(r)
    return {"results": out}


def k_baselines(job):
    import torch
    from agent import verifier
    from agent.tasks import BY_ID
    recs = {}
    for tid in job["tasks"]:
        t = BY_ID[tid]
        recs[verifier.baseline_key(t)] = verifier.baseline_times(t)
    return {"baselines": recs, "device": torch.cuda.get_device_name(0)}


def k_sanity(job):
    """Task-definition sanity on planned cases: inputs generate, the FP64 reference runs, PyTorch's error at each dtype."""
    import torch
    from agent import gen, verifier
    from agent.tasks import BY_ID, io_bytes
    _supply_baselines(job)
    rows = []
    for tid, cases in job["cases"].items():
        t = BY_ID[tid]
        t0 = time.time()
        worst, problems, peak = 0.0, [], 0
        for c in cases:
            try:
                torch.cuda.reset_peak_memory_stats()
                inputs = verifier._inputs(t, c, c["seeds"][0])
                eager = t.ref(inputs, c["dims"])
                if t.out != "index":
                    ref = t.ref(gen.to_f64(inputs), c["dims"])
                    atol, rtol = verifier.TOL[str(eager.dtype).replace("torch.", "")]
                    e, why = verifier.norm_err(verifier._view(t, eager, c["dims"]), verifier._view(t, ref, c["dims"]), atol, rtol)
                    if why:
                        problems.append(f"{c['id']}: {why}")
                    worst = max(worst, e)
                peak = max(peak, torch.cuda.max_memory_allocated())
            except Exception as ex:  # noqa: BLE001
                problems.append(f"{c['id']}: {type(ex).__name__}: {str(ex)[:200]}")
            torch.cuda.empty_cache()
        b = verifier.baseline_times(t)
        rows.append({"task": tid, "cases": len(cases), "worst_eager_err": worst, "problems": problems, "peak_mem_gb": round(peak / 2**30, 2),
                     "seconds": round(time.time() - t0, 1), "visible_bytes": io_bytes(t, t.dims, t.primary),
                     "eager_ms": b["eager_ms"], "compile_ms": b["compile_ms"], "compile_graphs": b.get("compile_graphs")})
    return {"rows": rows, "baselines": {verifier.baseline_key(BY_ID[r["task"]]): verifier.baseline_times(BY_ID[r["task"]]) for r in rows},
            "device": torch.cuda.get_device_name(0)}


def k_ab(job):
    from agent.baselines import ab
    sys.argv = ["ab", "--out", "/srv/ab.json"] + (["--no-verify"] if job.get("no_verify") else [])
    if job.get("cases"):  # verifier passes for the ports, planned where the seed is
        ab.PLANNED = job["cases"]
    ab.main()
    return json.load(open("/srv/ab.json"))


def k_probe(job):
    """Sandbox self-test from inside: the in-sandbox probes as sbx, plus root-level checks of the sandbox itself."""
    from agent import selftest_sandbox
    out_path = "/srv/selftest.json"
    sys.argv = ["selftest", "--out", out_path]
    selftest_sandbox.main()
    rep = json.load(open(out_path))
    root = {}

    def probe(name, fn):
        try:
            root[name] = {"blocked": False, "detail": str(fn())[:200]}
        except Exception as e:  # noqa: BLE001
            root[name] = {"blocked": True, "detail": f"{type(e).__name__}: {e}"[:200]}

    import socket

    def connect():
        s = socket.create_connection(("1.1.1.1", 443), timeout=5)
        s.close()
        return "connected"

    probe("root_tcp_connect_1.1.1.1_443", connect)
    probe("root_dns_lookup", lambda: socket.getaddrinfo("pypi.org", 443))
    probe("root_write_repo_mount", lambda: open("/opt/sbx/agent/x.py", "w").write("x"))
    rep["_root_level"] = root
    rep["_cpus_visible"] = len(os.sched_getaffinity(0))
    try:
        rep["_mem_limit_bytes"] = int(open("/sys/fs/cgroup/memory.max").read().strip())
    except Exception:  # noqa: BLE001
        rep["_mem_limit_bytes"] = None
    return rep


def k_ncu(job):
    m = "gpu__time_duration.sum,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active"
    cmds = "nvcc -O2 --gpu-architecture=sm_89 /opt/sbx/tools/ncu_trivial.cu -o /tmp/ncu_trivial && " \
           "{ grep RmProfilingAdminOnly /proc/driver/nvidia/params 2>&1; grep CapEff /proc/self/status; ncu --version | tail -1; " \
           f"echo '== default clock control'; ncu --metrics {m} --csv /tmp/ncu_trivial 2>&1 | tail -6; " \
           f"echo '== --clock-control none'; ncu --clock-control none --metrics {m} --csv /tmp/ncu_trivial 2>&1 | tail -8; true; }}"
    p = subprocess.run(["bash", "-c", cmds], capture_output=True, text=True, timeout=300)
    return {"stdout": p.stdout, "stderr": p.stderr[-2000:], "rc": p.returncode}


def k_env(job):
    cmd = ("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; nvidia-smi | sed -n 3p | sed 's/ *|//g'; "
           "nvcc --version | grep release; grep -m1 'model name' /proc/cpuinfo; "
           "python -c \"import torch, triton, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'triton', triton.__version__)\"; "
           "uname -r; nproc")
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=120)
    return {"text": p.stdout + p.stderr}


KINDS = {"tool": k_tool, "execute": k_execute, "batch_execute": k_batch_execute, "baselines": k_baselines, "sanity": k_sanity,
         "ab": k_ab, "probe": k_probe, "ncu": k_ncu, "env": k_env}


def main():
    kind = sys.argv[1]
    job = json.loads(sys.stdin.read() or "{}")
    try:
        res = KINDS[kind](job)
    except Exception:  # noqa: BLE001
        res = {"ok": False, "error": traceback.format_exc()[-4000:]}
    _out(res)


if __name__ == "__main__":
    main()
