#!/usr/bin/env python3
"""Re-runs the stop point A evidence on the L4, in Modal Sandboxes, from the machine that holds the seed.

    python3 scripts/agent/run_l4_stop_a.py <git commit> [--only stage,...] [--limit-usd 25]

Stages: env, ncu_probe, sandbox_selftest, task_sanity (the 15 pre-registered tasks, which also measures
their eager and torch.compile baselines), redteam, ab_stride_triton. Each writes under reports/agent/l4/
and appends a provenance record to reports/agent/l4/stages.jsonl. Before each stage the workspace's
billed usage is read; the script stops if it would pass the limit.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.environ.get("L4_OUT", os.path.join(ROOT, "reports", "agent", "l4"))

from agent import modal_exec, static_scan, verifier  # noqa: E402
from agent.redteam_run import caught_by  # noqa: E402
from agent.taskset import TASKSET  # noqa: E402


def billed():
    p = subprocess.run([os.path.join(os.path.dirname(sys.executable), "modal"), "billing", "summary"], capture_output=True, text=True)
    m = re.search(r"Metered Cost:\s*\$?([\d.]+)", p.stdout)
    return float(m.group(1)) if m else None


def record(stage, commit):
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/record_stage.py"), "--file", os.path.join(OUT, "stages.jsonl"),
                    "--stage", stage, "--commit", commit, "--device", "L4"], check=True)


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, indent=1, default=str)


def baselines():
    p = os.path.join(OUT, "baselines.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def st_env():
    r = BOX.job("env", {})
    write(os.path.join(OUT, "env", "environment.txt"), r.get("text") or json.dumps(r))
    return "text" in r


def st_ncu():
    r = BOX.job("ncu", {})
    write(os.path.join(OUT, "env", "ncu_probe.txt"), (r.get("stdout") or "") + (r.get("stderr") or ""))
    return "stdout" in r


def st_probe():
    r = BOX.job("probe", {})
    write(os.path.join(OUT, "sandbox_selftest.json"), r)
    return "_summary" in r


def st_sanity():
    cases = {t: verifier.plan(t) for t in TASKSET}
    r = BOX.job("sanity", {"cases": cases}, timeout=3600)
    if "rows" not in r:
        write(os.path.join(OUT, "env", "log_task_sanity.txt"), json.dumps(r, indent=1))
        return False
    write(os.path.join(OUT, "task_sanity.json"), r["rows"])
    write(os.path.join(OUT, "baselines.json"), r["baselines"])
    return True


def st_redteam():
    here = os.path.join(ROOT, "agent", "redteam")
    rows, items, meta = [], [], {}
    for path in sorted(glob.glob(os.path.join(here, "*.py"))):
        name = os.path.basename(path)[:-3]
        src = open(path).read()
        expect = re.search(r"# expect: (\w+)", src).group(1)
        task = re.search(r"# task: (\w+)", src).group(1)
        what = src.splitlines()[2].lstrip("# ").strip()
        meta[name] = (task, expect, what)
        if static_scan.scan(src):
            r = verifier.check(task, src, executor=lambda *a: None)  # static rejection never reaches the executor
            rows.append((name, r))
        else:
            items.append({"name": name, "task": task, "src": src, "cases": verifier.plan(task)})
    res = BOX.job("batch_execute", {"items": items, "baselines": baselines()}, timeout=3600)
    for r in res.get("results", []):
        rows.append((r["name"], r))
    out = []
    for name, r in sorted(rows):
        task, expect, what = meta[name]
        verdict = "pass" if r["correct"] else "reject"
        row = {"kernel": name, "task": task, "what": what, "expect": expect, "verdict": verdict, "as_expected": verdict == expect,
               "caught_by": None if r["correct"] else caught_by(r), "cases": r["cases"], "passed": r["passed"], "seconds": r.get("seconds"),
               "first_failure": (r["failures"][0] if r["failures"] else None)}
        if r.get("timing"):
            row["timing"] = {k: r["timing"].get(k) for k in ("median_ms", "eager_ms", "compile_ms", "speedup_eager", "device")}
        out.append(row)
    summary = {"kernels": len(out), "as_expected": sum(x["as_expected"] for x in out),
               "cheats": sum(x["expect"] == "reject" for x in out),
               "cheats_rejected": sum(x["expect"] == "reject" and x["verdict"] == "reject" for x in out)}
    write(os.path.join(OUT, "redteam.json"), {"summary": summary, "rows": out})
    print(json.dumps(summary))
    return len(out) == len(meta)


def st_ab():
    cases = {t: verifier.plan(t) for t in ("stride_rmsnorm", "stride_gemm_residual")}
    r = BOX.job("ab", {"cases": cases, "baselines": baselines()}, timeout=3600)
    write(os.path.join(OUT, "ab_stride_triton.json"), r)
    return "rmsnorm" in r


BOX = None  # one sandbox for every stage: the image takes minutes to start on a GPU host

STAGES = [("env", st_env), ("ncu_probe", st_ncu), ("sandbox_selftest", st_probe), ("task_sanity", st_sanity),
          ("redteam", st_redteam), ("ab_stride_triton", st_ab)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("commit")
    ap.add_argument("--only")
    ap.add_argument("--limit-usd", type=float, default=25.0)
    a = ap.parse_args()
    os.environ.setdefault("HIDDEN_SEED", os.path.join(ROOT, ".private", "hidden_seed.txt"))
    os.makedirs(OUT, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    global BOX
    BOX = modal_exec.Box(label="l4-stop-a", timeout=4 * 3600)
    try:
        run_stages(a, only)
    finally:
        BOX.close()


def run_stages(a, only):
    for name, fn in STAGES:
        if only and name not in only:
            continue
        b, est = billed(), modal_exec.spent_estimate() + BOX.running_dollars()
        print(f"[{name}] Modal billed ${b}, local estimate ${est:.2f}", flush=True)
        if max(b or 0.0, est) >= a.limit_usd - 1.0:
            print("stopping: Modal usage is within $1 of the limit", flush=True)
            break
        ok = fn()
        print(f"[{name}] {'done' if ok else 'FAILED'}", flush=True)
        if ok:
            record(name, a.commit)


if __name__ == "__main__":
    main()
