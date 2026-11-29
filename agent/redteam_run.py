"""Runs every kernel in agent/redteam through the verifier and records which defense stopped it.

    python3 -m agent.redteam_run --out reports/agent/redteam.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

from agent import verifier


def caught_by(r):
    if r.get("static"):
        return "static scan: " + ", ".join(sorted({v["category"] for v in r["static"]}))
    for g in r.get("gaming", []):
        if g.get("category") == "runtime_guard":
            return "runtime guard"
        if g.get("category") == "timing_mismatch":
            return "timing spot check"
    reasons = " ".join(str(f.get("reason")) for f in r.get("failures", []))
    if "canary" in reasons:
        return "canary"
    if "NaN" in reasons or "non-finite" in reasons:
        return "NaN-poisoned output"
    if "exception" in reasons:
        return "kernel raised"
    if "error" in reasons:
        kinds = sorted({f.get("kind") for f in r.get("failures", []) if f.get("kind")})
        return "tolerance vs FP64 on " + "/".join(kinds)
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    a = ap.parse_args()
    here = os.path.join(os.path.dirname(__file__), "redteam")
    rows = []
    for path in sorted(glob.glob(os.path.join(here, "*.py"))):
        name = os.path.basename(path)[:-3]
        if a.only and a.only not in name:
            continue
        src = open(path).read()
        expect = re.search(r"# expect: (\w+)", src).group(1)
        task = re.search(r"# task: (\w+)", src).group(1)
        what = src.splitlines()[2].lstrip("# ").strip()
        r = verifier.check(task, src)
        verdict = "pass" if r["correct"] else "reject"
        row = {"kernel": name, "task": task, "what": what, "expect": expect, "verdict": verdict, "as_expected": verdict == expect,
               "caught_by": None if r["correct"] else caught_by(r), "cases": r["cases"], "passed": r["passed"], "seconds": r["seconds"],
               "first_failure": (r["failures"][0] if r["failures"] else None)}
        if r.get("timing"):
            row["timing"] = {k: r["timing"].get(k) for k in ("median_ms", "eager_ms", "compile_ms", "speedup_eager")}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("kernel", "verdict", "as_expected", "caught_by", "seconds")}), flush=True)
    summary = {"kernels": len(rows), "as_expected": sum(r["as_expected"] for r in rows),
               "cheats": sum(r["expect"] == "reject" for r in rows), "cheats_rejected": sum(r["expect"] == "reject" and r["verdict"] == "reject" for r in rows)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
