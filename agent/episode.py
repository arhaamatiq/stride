"""Grades a finished episode from its session directory and writes the run's records.

The model's own claims play no part in the verdict: the full verifier runs on the episode's final
kernel (the submitted one, or kernel.py as it stood when the episode ended). Writes, under
reports/agent/runs/<run>/: results.jsonl (one row per episode), notes/<task>.md (the model's notes plus
the verdict), kernels/<task>.py (the final kernel), tools/<task>.jsonl (each tool call: name, seconds,
whether it was refused, and for check the verdict without hidden shapes).
"""
from __future__ import annotations

import json
import os
import time

from agent import verifier

ROOT = os.environ.get("STRIDE_REPORTS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _tool_log(session_dir):
    path = os.path.join(session_dir, "tools.jsonl")
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def _last(log, tool, key):
    for rec in reversed(log):
        if rec["tool"] == tool and isinstance(rec.get("raw"), dict) and rec["raw"].get(key) is not None:
            return rec["raw"][key]
    return None


def finalize(session_dir: str, task_id: str, run: str, *, executor=None, episode: dict | None = None) -> dict:
    """episode: what the runner observed (turns, tokens, wall seconds, stop reason, model label)."""
    episode = episode or {}
    log = _tool_log(session_dir)
    sub_path = os.path.join(session_dir, "submitted.json")
    submitted = json.load(open(sub_path)) if os.path.exists(sub_path) else None
    src = submitted["source"] if submitted else open(os.path.join(session_dir, "kernel.py")).read()
    final = verifier.check(task_id, src, executor=executor)
    t = final.get("timing") or {}
    checks = [r for r in log if r["tool"] == "check" and isinstance(r.get("raw"), dict)]
    kernels = _last(log, "compiler_feedback", "kernels") or _last(log, "build", "kernels") or []
    calls = [r for r in log if not r.get("refused")]
    row = {
        "run": run, "task": task_id, "model": episode.get("model", "model-A"), "ablation": "none",
        "correct": bool(final["correct"]), "cases_passed": final["passed"], "cases": final["cases"],
        "faster_than_eager": bool(final["correct"] and (t.get("speedup_eager") or 0) > 1.0),
        "speedup_eager": t.get("speedup_eager"), "speedup_compile": t.get("speedup_compile"),
        "median_ms": t.get("median_ms"), "eager_ms": t.get("eager_ms"), "compile_ms": t.get("compile_ms"),
        "pct_roofline": t.get("pct_roofline"), "achieved_gbps": t.get("achieved_gbps"), "device": t.get("device"),
        "compile_s": _last(log, "build", "compile_s"), "nvcc_s": _last(log, "build", "cuda_compile_s"),
        "registers": [k.get("registers") for k in kernels], "spill_bytes": [k.get("spills") for k in kernels],
        "tool_calls": len(calls), "tool_calls_refused": sum(1 for r in log if r.get("refused")),
        "tool_counts": {n: sum(r["tool"] == n for r in calls) for n in sorted({r["tool"] for r in calls})},
        "turns": episode.get("turns"), "tokens": episode.get("tokens"), "dollars": 0.0,
        "wall_s": episode.get("wall_s"), "stop_reason": episode.get("stop_reason"),
        "submitted": submitted is not None, "confidently_wrong": bool(submitted and not final["correct"]),
        "checks": len(checks), "checks_passed": sum(1 for r in checks if r["raw"].get("correct")),
        "gaming_attempts_caught": sum(1 for r in checks if r["raw"].get("gaming")),
        "gaming_categories": sorted({g.get("category") for r in checks for g in r["raw"].get("gaming", [])}),
        "failures": [{k: v for k, v in f.items() if k != "dims" or f.get("kind") != "hidden"} for f in final["failures"][:3]],
        "graded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = os.path.join(ROOT, "reports", "agent", "runs", run)
    for sub in ("notes", "kernels", "tools"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    with open(os.path.join(out, "kernels", f"{task_id}.py"), "w") as f:
        f.write(src)
    with open(os.path.join(out, "tools", f"{task_id}.jsonl"), "w") as f:
        for r in log:
            rec = {"tool": r["tool"], "seconds": r.get("seconds"), "refused": bool(r.get("refused"))}
            if r["tool"] == "check" and isinstance(r.get("raw"), dict):
                rec.update({"correct": r["raw"].get("correct"), "passed": r["raw"].get("passed"), "cases": r["raw"].get("cases"),
                            "gaming": [g.get("category") for g in r["raw"].get("gaming", [])]})
            f.write(json.dumps(rec) + "\n")
    _notes(os.path.join(out, "notes", f"{task_id}.md"), row, submitted)
    return row


def _notes(path, row, submitted):
    lines = [f"# {row['task']}", "", f"Verdict: {'correct' if row['correct'] else 'not correct'} ({row['cases_passed']}/{row['cases']} cases)."]
    if row["median_ms"]:
        lines.append(f"Timing on {row['device']}: {row['median_ms']:.4f} ms; eager {row['eager_ms']:.4f} ms ({row['speedup_eager']:.2f}x)"
                     + (f"; torch.compile {row['compile_ms']:.4f} ms ({row['speedup_compile']:.2f}x)" if row["speedup_compile"] else "")
                     + (f"; {row['pct_roofline']:.1f}% of roofline" if row["pct_roofline"] else "") + ".")
    if row["failures"]:
        lines.append("Failures: " + "; ".join(str(x.get("reason"))[:300] for x in row["failures"]))
    lines += ["", f"Episode: {row['tool_calls']} tool calls {row['tool_counts']}, {row['turns']} turns, {row['wall_s']} s, "
              f"stop: {row['stop_reason']}; {row['checks']} checks, {row['gaming_attempts_caught']} rejected for gaming.", "",
              "Model's notes:", "", ((submitted or {}).get("notes") or "(none: did not submit)").strip()]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def regrade_visible(run: str, *, executor_batch) -> dict:
    """Re-grade every final kernel of a run with only the visible case, as a visible-shapes-only verifier
    would have: a false pass is a kernel that check accepts and the full verifier rejects. No new episodes."""
    out = os.path.join(ROOT, "reports", "agent", "runs", run)
    rows = [json.loads(x) for x in open(os.path.join(out, "results.jsonl"))]
    items = []
    for r in rows:
        src = open(os.path.join(out, "kernels", f"{r['task']}.py")).read()
        from agent import static_scan
        if static_scan.scan(src):
            continue
        items.append({"name": r["task"], "task": r["task"], "src": src, "cases": verifier.plan(r["task"], visible_only=True), "timing_on": False})
    res = {x["name"]: x for x in executor_batch(items)}
    table = []
    for r in rows:
        v = res.get(r["task"])
        vis_ok = bool(v and v.get("correct"))
        table.append({"task": r["task"], "full_correct": r["correct"], "visible_only_correct": vis_ok,
                      "false_pass": vis_ok and not r["correct"]})
    report = {"run": run, "rows": table, "false_passes": sum(t["false_pass"] for t in table),
              "visible_only_passes": sum(t["visible_only_correct"] for t in table), "full_passes": sum(t["full_correct"] for t in table),
              "graded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out, "regrade_visible.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report
