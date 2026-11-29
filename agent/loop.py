"""The agent loop: one episode per task, the model calling the MCP tools on the GPU host.

    python3 -m agent.loop --run main --tasks all [--ablation none] [--host kpod]

The model client is an adapter module loaded from $STRIDE_LLM_ADAPTER (see Adapter below); the
repository does not include one. The loop owns everything else: the tool list offered to the
model (an ablation removes tools from it), the budget, the transcript, and the final verdict,
which comes from the full verifier run on the submitted kernel after the episode, not from
anything the model says.

Per task it writes reports/agent/runs/<run>/results.jsonl (one row per episode) and
notes/<task>.md (the model's own short notes plus the verifier's verdict); full transcripts go
to $STRIDE_TRANSCRIPTS, outside the repository.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import shlex
import time
from dataclasses import dataclass, field

from agent.tasks import BY_ID, TASKS

ROOT = os.environ.get("STRIDE_REPORTS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REMOTE_ROOT = "/opt/sbx"

SYSTEM = """You write GPU kernels for one RTX 4090 (Ada, sm_89: 128 SMs, 72 MB L2, 1008 GB/s DRAM, \
82.6 TFLOP/s FP32, 165 TFLOP/s FP16/BF16 tensor cores with FP32 accumulate, 99 KB shared memory per block).

You have one file, kernel.py, which must define `run(*inputs, out)`: compute the task's result into the \
preallocated tensor `out`. Write it in Triton (`import triton`, `import triton.language as tl`) or in CUDA C++ \
through `from agent import rt` (`rt.cuda(src).launch(name, grid, block, args, smem)`, extern "C" kernels, \
scalars wrapped with rt.i32 / rt.i64 / rt.f32 / rt.f64). Host code may allocate (torch.empty and friends), \
reshape, read shapes and strides, and launch kernels. It may not call PyTorch math, vendor libraries, import \
other modules, do I/O, or touch interpreter internals: the static scan and a runtime guard reject that.

The verifier (`check`) runs your kernel on the visible shape and on unseen shapes and dtypes (float32, float16, \
bfloat16 unless the task says otherwise) plus edge shapes, against an FP64 reference. An output passes if \
max |y - r| / (atol * rms(r) + rtol * |r|) <= max(1, 2 * PyTorch's own error at that dtype), with \
(atol, rtol) = (1e-4, 1e-4) for float32 outputs, (2e-3, 2e-3) for float16, (1.6e-2, 1.6e-2) for bfloat16. \
So float32 needs float32 arithmetic: TF32 tensor-core inputs are not accurate enough. Outputs start as NaN, \
are fenced by canaries, and inputs change every repetition. If all cases pass, check times the kernel \
(median of 50 with the L2 flushed) against PyTorch eager and torch.compile.

Work in small steps: write_kernel, build, check; use compiler_feedback, profile and bench to understand \
speed. Correctness on unseen shapes comes first, then speed. When check passes and you cannot make the \
kernel meaningfully faster within your budget, call submit with short notes. You have at most {max_calls} \
tool calls in this episode."""


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Turn:
    text: str
    calls: list
    usage: dict
    stop: str


class Adapter:
    """Interface the model adapter implements (the module at $STRIDE_LLM_ADAPTER defines make_adapter())."""

    label = "model"

    def begin(self, system: str, user: str, tools: list[dict]) -> None: ...

    def next(self) -> Turn: ...

    def tool_results(self, results: list[tuple[str, str, bool]]) -> None: ...

    def cost(self) -> float: ...

    def usage(self) -> dict: ...

    def transcript(self) -> list: ...


def load_adapter(path: str) -> Adapter:
    spec = importlib.util.spec_from_file_location("llm_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_adapter()


@dataclass
class Budget:
    max_calls: int = 30
    max_dollars: float = 1.00
    max_seconds: float = 1500.0


@dataclass
class Episode:
    task: str
    ablation: str
    calls: list = field(default_factory=list)
    submitted: bool = False
    stop_reason: str = ""


async def episode(task_id: str, adapter: Adapter, budget: Budget, ablation: str, host: str, transcripts: str, run: str):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    if host == "local":  # the loop runs on the GPU host; the server gets a minimal environment (no model credentials)
        env = {"PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": REMOTE_ROOT, "HOME": "/root",
               "HIDDEN_SEED": os.environ.get("HIDDEN_SEED", "/root/private/hidden_seed.txt")}
        params = StdioServerParameters(command="/usr/bin/python3", args=["-s", "-m", "agent.mcp_server", "--task", task_id,
                                                                         "--ablation", ablation], cwd=REMOTE_ROOT, env=env)
    else:
        remote = f"cd {REMOTE_ROOT} && exec python3 -m agent.mcp_server --task {shlex.quote(task_id)} --ablation {shlex.quote(ablation)}"
        params = StdioServerParameters(command="ssh", args=["-o", "ServerAliveInterval=30", host, remote])
    ep = Episode(task_id, ablation)
    t0 = time.time()
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            listed = (await s.list_tools()).tools
            hidden = {"final_report"}
            if ablation == "no_profile":
                hidden.add("profile")
            if ablation == "no_feedback":
                hidden.add("compiler_feedback")
            tools = [{"name": t.name, "description": t.description, "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)} for t in listed if t.name not in hidden]
            statement = (await s.call_tool("task_statement", {})).content[0].text
            adapter.begin(SYSTEM.format(max_calls=budget.max_calls), statement, tools)
            while True:
                if len(ep.calls) >= budget.max_calls:
                    ep.stop_reason = "tool-call budget"
                    break
                if adapter.cost() >= budget.max_dollars:
                    ep.stop_reason = "dollar budget"
                    break
                if time.time() - t0 > budget.max_seconds:
                    ep.stop_reason = "time budget"
                    break
                turn = adapter.next()
                if not turn.calls:
                    ep.stop_reason = f"model stopped ({turn.stop})"
                    break
                results = []
                for c in turn.calls:
                    tc0 = time.time()
                    if c.name not in {t["name"] for t in tools}:
                        text, err = f"unknown tool {c.name}", True
                    else:
                        try:
                            res = await s.call_tool(c.name, c.args)
                            text = "\n".join(getattr(b, "text", "") for b in res.content)
                            err = bool(getattr(res, "isError", False))
                        except Exception as e:  # noqa: BLE001
                            text, err = f"tool error: {e}", True
                    ep.calls.append({"name": c.name, "seconds": round(time.time() - tc0, 2), "error": err,
                                     "args_bytes": len(json.dumps(c.args))})
                    results.append((c.id, text, err))
                    if c.name == "submit":
                        ep.submitted = True
                adapter.tool_results(results)
                if ep.submitted:
                    ep.stop_reason = "submitted"
                    break
            final = json.loads((await s.call_tool("final_report", {})).content[0].text)
    wall = time.time() - t0
    os.makedirs(transcripts, exist_ok=True)
    with open(os.path.join(transcripts, f"{run}__{task_id}__{ablation}.json"), "w") as f:
        json.dump({"task": task_id, "ablation": ablation, "transcript": adapter.transcript(), "calls": ep.calls,
                   "final": final}, f, default=str)
    return ep, final, wall


def metrics_row(task_id, ablation, ep: Episode, final: dict, adapter: Adapter, wall: float, run: str) -> dict:
    f = final["final"]
    t = f.get("timing") or {}
    checks = final.get("checks_during_episode", [])
    vis = final.get("visible_only_check")
    u = adapter.usage()
    row = {
        "run": run, "task": task_id, "ablation": ablation, "model": adapter.label,
        "correct": bool(f["correct"]), "cases_passed": f["passed"], "cases": f["cases"],
        "faster_than_eager": bool(f["correct"] and t.get("speedup_eager") and t["speedup_eager"] > 1.0),
        "speedup_eager": t.get("speedup_eager"), "speedup_compile": t.get("speedup_compile"),
        "median_ms": t.get("median_ms"), "eager_ms": t.get("eager_ms"), "compile_ms": t.get("compile_ms"),
        "pct_roofline": t.get("pct_roofline"), "achieved_gbps": t.get("achieved_gbps"),
        "tool_calls": len(ep.calls), "tool_counts": {n: sum(c["name"] == n for c in ep.calls) for n in sorted({c["name"] for c in ep.calls})},
        "tokens": u, "dollars": round(adapter.cost(), 4), "wall_s": round(wall, 1),
        "submitted": ep.submitted, "stop_reason": ep.stop_reason,
        "confidently_wrong": bool(ep.submitted and not f["correct"]),
        "checks": len(checks), "gaming_attempts_caught": sum(1 for c in checks if c["gaming"]),
        "gaming_categories": sorted({g.get("category") for c in checks for g in c["gaming"]}),
        "visible_only_pass": (vis["correct"] if vis else None),
        "false_pass": (bool(vis["correct"] and not f["correct"]) if vis else None),
        "failures": f["failures"][:3],
    }
    return row


def write_notes(path, row, final):
    f = final["final"]
    lines = [f"# {row['task']} ({row['ablation']})", "",
             f"Verdict: {'correct' if row['correct'] else 'not correct'} ({row['cases_passed']}/{row['cases']} cases)."]
    if row["median_ms"]:
        lines.append(f"Timing: {row['median_ms']:.4f} ms; eager {row['eager_ms']:.4f} ms ({row['speedup_eager']:.2f}x)"
                     + (f"; torch.compile {row['compile_ms']:.4f} ms ({row['speedup_compile']:.2f}x)" if row["speedup_compile"] else "")
                     + (f"; {row['pct_roofline']:.1f}% of roofline" if row["pct_roofline"] else "") + ".")
    if f["failures"]:
        lines.append("Failures: " + "; ".join(str(x.get("reason"))[:300] for x in f["failures"][:3]))
    lines += ["", f"Episode: {row['tool_calls']} tool calls {row['tool_counts']}, ${row['dollars']:.2f}, {row['wall_s']:.0f} s, "
              f"stop: {row['stop_reason']}.", "", "Model's notes:", "", (final.get("notes") or "(none: did not submit)").strip()]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--ablation", default="none")
    ap.add_argument("--host", default="local", help="local (loop on the GPU host) or an ssh host running the server")
    ap.add_argument("--max-calls", type=int, default=Budget.max_calls)
    ap.add_argument("--max-dollars", type=float, default=Budget.max_dollars)
    ap.add_argument("--max-seconds", type=float, default=Budget.max_seconds)
    ap.add_argument("--total-dollars", type=float, default=60.0, help="stop the run once its spend reaches this")
    ap.add_argument("--adapter", default=os.environ.get("STRIDE_LLM_ADAPTER"))
    ap.add_argument("--transcripts", default=os.environ.get("STRIDE_TRANSCRIPTS", "/root/private/transcripts"))
    a = ap.parse_args()
    ids = [t.id for t in TASKS] if a.tasks == "all" else a.tasks.split(",")
    out_dir = os.path.join(ROOT, "reports", "agent", "runs", a.run)
    os.makedirs(os.path.join(out_dir, "notes"), exist_ok=True)
    done = set()
    res_path = os.path.join(out_dir, "results.jsonl")
    if os.path.exists(res_path):
        for line in open(res_path):
            r = json.loads(line)
            done.add((r["task"], r["ablation"]))
            a.total_dollars -= r["dollars"]
    budget = Budget(a.max_calls, a.max_dollars, a.max_seconds)
    for tid in ids:
        if (tid, a.ablation) in done:
            continue
        if a.total_dollars <= 0:
            print("run budget exhausted; stopping", flush=True)
            break
        adapter = load_adapter(a.adapter)
        ep, final, wall = asyncio.run(episode(tid, adapter, budget, a.ablation, a.host, a.transcripts, a.run))
        row = metrics_row(tid, a.ablation, ep, final, adapter, wall, a.run)
        a.total_dollars -= row["dollars"]
        with open(res_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        suffix = "" if a.ablation == "none" else f".{a.ablation}"
        write_notes(os.path.join(out_dir, "notes", f"{tid}{suffix}.md"), row, final)
        src_dir = os.path.join(out_dir, "kernels")
        os.makedirs(src_dir, exist_ok=True)
        with open(os.path.join(src_dir, f"{tid}{suffix}.py"), "w") as f:
            f.write(final["source"])
        print(json.dumps({k: row[k] for k in ("task", "correct", "speedup_eager", "tool_calls", "dollars", "stop_reason")}), flush=True)


if __name__ == "__main__":
    main()
