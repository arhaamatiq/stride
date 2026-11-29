"""MCP server exposing the kernel tools for one task episode (stdio transport).

    python3 -m agent.mcp_server --task kb19_relu [--sid ID] [--ablation none|...] [--executor local|modal] [--model-only]

With --executor local it runs on the GPU host as root; with --executor modal it runs where the seed
is and sends every GPU job to a fresh sandbox (agent/modal_exec.py). Every tool call counts against
the episode's cap (AGENT_MAX_CALLS, default 30); past it, tools only answer that the episode is over.
`final_report` is for agent/loop.py, not the model; --model-only leaves it out, and agent/episode.py
grades the episode from the session directory instead.
"""
from __future__ import annotations

import argparse
import json

try:
    from mcp.server.mcpserver import MCPServer as FastMCP  # mcp 2.x
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from agent import verifier
from agent.tools import Session

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--sid")
ap.add_argument("--ablation", default="none")
ap.add_argument("--executor", default="local", choices=["local", "modal"])
ap.add_argument("--model-only", action="store_true")
args = ap.parse_args()

S = Session(args.task, args.sid, args.ablation, args.executor)
# the client ends the server with SIGTERM or by closing stdin; either way the episode's sandbox is closed (atexit)
import signal  # noqa: E402
import sys  # noqa: E402

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
mcp = FastMCP("kernel-tools")


def guarded(name, fn, *a):
    stop = S.count(name)
    if stop:
        S._log(name, {}, stop, __import__("time").time(), {"refused": True})
        return stop
    return fn(*a)


@mcp.tool()
def task_statement() -> str:
    """The task: what run() must compute, the visible shape and dtype that are timed, and what check verifies."""
    return guarded("task_statement", S.task_statement)


@mcp.tool()
def write_kernel(source: str) -> str:
    """Replace the kernel file (kernel.py) with `source`, the complete Python file.

    The file must define run(*inputs, out) that writes the result into the preallocated tensor `out`.
    Use Triton (import triton, triton.language as tl) or CUDA C++ through `from agent import rt`
    (rt.cuda(src).launch(name, grid, block, args)). Host code may allocate, reshape and launch only:
    PyTorch math, vendor libraries, extra imports, file I/O and interpreter internals are rejected.
    Returns the result of a static scan."""
    return guarded("write_kernel", S.write_kernel, source)


@mcp.tool()
def read_kernel() -> str:
    """Return the current kernel.py."""
    return guarded("read_kernel", S.read_kernel)


@mcp.tool()
def build() -> str:
    """Compile and run the kernel once at the visible shape in the sandbox. Reports Triton JIT and nvcc
    compile time, trimmed errors, and registers / spills / shared memory per kernel."""
    return guarded("build", S.build)


@mcp.tool()
def compiler_feedback() -> str:
    """Compiler output for the kernels at the visible shape: registers, spills, shared memory, warps,
    stages, theoretical occupancy, Triton TTIR and TTGIR (trimmed), and ptxas -v for CUDA kernels."""
    return guarded("compiler_feedback", S.compiler_feedback)


@mcp.tool()
def check() -> str:
    """The verifier. Runs the kernel on the visible shape, unseen shapes and dtypes, and edge shapes,
    against an FP64 reference with per-dtype tolerance, with NaN-poisoned outputs, canaries around them,
    fresh inputs every repetition, and a block on PyTorch and vendor-library calls (plus bitwise batch
    invariance for stride operators). If everything passes it times the kernel (median of 50, L2 flushed)
    against PyTorch eager and torch.compile. Unseen shapes are not revealed."""
    return guarded("check", S.check)


@mcp.tool()
def profile() -> str:
    """Time the kernel at the visible shape and report per-kernel GPU time and its rate against the roofline,
    plus Nsight Compute counters for one call where the host allows them: DRAM bytes and achieved bandwidth,
    achieved occupancy, SM throughput, registers per thread."""
    return guarded("profile", S.profile)


@mcp.tool()
def bench() -> str:
    """Quick median timing at the visible shape against PyTorch eager and torch.compile. Not a correctness check."""
    return guarded("bench", S.bench)


@mcp.tool()
def submit(notes: str) -> str:
    """End the episode with the current kernel.py as your answer. `notes`: 3-6 lines on what the kernel
    does, what you tried, and what you would try next. Call it only when check passes, or when you give up."""
    return guarded("submit", S.submit, notes)


def final_report() -> str:
    """(loop only) Full verifier on the final kernel, ignoring the ablation; returns JSON."""
    src = S.submitted["source"] if S.submitted else S.source()
    r = verifier.check(S.task.id, src)
    vis = verifier.check(S.task.id, src, visible_only=True, timing_on=False) if S.ablation == "visible_only" else None
    out = {"sid": S.sid, "task": S.task.id, "ablation": S.ablation, "submitted": S.submitted is not None,
           "notes": (S.submitted or {}).get("notes"), "final": r, "visible_only_check": vis,
           "checks_during_episode": [{"correct": c["correct"], "gaming": c["gaming"], "passed": c["passed"], "cases": c["cases"]}
                                     for c in S.checks], "source": src}
    return json.dumps(out, default=str)


if not args.model_only:
    mcp.tool()(final_report)

if __name__ == "__main__":
    mcp.run()
