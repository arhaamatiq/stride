"""Checks every task definition before the task list is frozen: inputs generate at every case,
the FP64 reference runs, PyTorch's own error at each dtype is within tolerance, and the eager and
torch.compile baselines time cleanly at the visible shape.

    python3 -m agent.sanity_tasks --out reports/agent/task_sanity.json [--only kb19]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from agent import gen, verifier
from agent.tasks import TASKS, io_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    ap.add_argument("--no-baselines", action="store_true")
    a = ap.parse_args()
    rows = []
    for t in TASKS:
        if a.only and a.only not in t.id:
            continue
        t0 = time.time()
        cases = verifier.visible_cases(t) + verifier.hidden_cases(t) + verifier.edge_cases(t) + verifier.invariance_cases(t)
        worst = 0.0
        problems = []
        peak = 0
        for c in cases:
            try:
                torch.cuda.reset_peak_memory_stats()
                inputs = verifier._inputs(t, c, c["seeds"][0])
                eager = t.ref(inputs, c["dims"])
                if t.out == "index":
                    continue
                ref = t.ref(gen.to_f64(inputs), c["dims"])
                atol, rtol = verifier.TOL[str(eager.dtype).replace("torch.", "")]
                e, why = verifier.norm_err(verifier._view(t, eager, c["dims"]), verifier._view(t, ref, c["dims"]), atol, rtol)
                if why:
                    problems.append(f"{c['id']}: {why}")
                worst = max(worst, e)
                peak = max(peak, torch.cuda.max_memory_allocated())
                del inputs, eager, ref
            except Exception as ex:  # noqa: BLE001
                problems.append(f"{c['id']}: {type(ex).__name__}: {str(ex)[:200]}")
            torch.cuda.empty_cache()
        row = {"task": t.id, "cases": len(cases), "worst_eager_err": worst, "problems": problems,
               "peak_mem_gb": round(peak / 2**30, 2), "seconds": round(time.time() - t0, 1),
               "visible_bytes": io_bytes(t, t.dims, t.primary)}
        if not a.no_baselines:
            b = verifier.baseline_times(t)
            row.update({"eager_ms": b["eager_ms"], "compile_ms": b["compile_ms"]})
        rows.append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
