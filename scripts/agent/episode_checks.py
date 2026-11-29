#!/usr/bin/env python3
"""Summarizes every check the model ran during a run's episodes, from the tool server's session logs:
pass or fail, and which kinds of case failed (visible, hidden, edge, invariance, static, guard, timing).
Hidden shapes are not written. A check that failed while its visible case passed is one a
visible-shapes-only verifier would have accepted.

    python3 scripts/agent/episode_checks.py --run main --sessions <dir> --meta <dir with <task>.meta.json>
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "reports", "agent", "runs", a.run)
    rows = [json.loads(x) for x in open(os.path.join(out_dir, "results.jsonl"))]
    checks = []
    for r in rows:
        sid = json.load(open(os.path.join(a.meta, f"{r['task']}.meta.json")))["sid"]
        for i, rec in enumerate(json.loads(x) for x in open(os.path.join(a.sessions, sid, "tools.jsonl"))):
            if rec["tool"] != "check" or not isinstance(rec.get("raw"), dict):
                continue
            raw = rec["raw"]
            fails = raw.get("failures", [])
            kinds = sorted({f.get("kind") or f.get("case") for f in fails})
            visible_failed = any(f.get("case") == "v0" for f in fails) or any(k in ("all", "static", "guard") for k in kinds)
            checks.append({"task": r["task"], "correct": bool(raw.get("correct")), "passed": raw.get("passed"), "cases": raw.get("cases"),
                           "failed_kinds": kinds, "static": [v.get("detail") for v in raw.get("static") or []],
                           "visible_only_would_pass": (not raw.get("correct")) and not visible_failed})
    rep = {"run": a.run, "checks": len(checks), "passed": sum(c["correct"] for c in checks),
           "failed": sum(not c["correct"] for c in checks),
           "failed_but_visible_passed": sum(c["visible_only_would_pass"] for c in checks), "rows": checks}
    with open(os.path.join(out_dir, "checks_during_episodes.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print({k: rep[k] for k in ("checks", "passed", "failed", "failed_but_visible_passed")})


if __name__ == "__main__":
    main()
