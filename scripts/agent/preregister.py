#!/usr/bin/env python3
"""Writes docs/agent/PREREGISTRATION.md: the frozen task list, case protocol, tolerances, timing
protocol, agent protocol, and the SHA-256 of the hidden-shape seed file and of the files that
define them. Committed before the first agent run; nothing it lists changes afterwards.

    python3 scripts/agent/preregister.py --seed-sha256 <hex>     (the seed itself is not in the repo)
"""
import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

FROZEN = ["agent/tasks.py", "agent/taskset.py", "agent/gen.py", "agent/timing.py", "agent/verifier.py", "agent/harness.py",
          "agent/static_scan.py", "agent/prompt.py", "agent/episode.py"]
FIRST = "a8644c1"


def sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-sha256", required=True)
    a = ap.parse_args()
    from agent import timing, verifier
    from agent.tasks import BY_ID, KB_COMMIT
    from agent.taskset import GROUPS, PER_GROUP, TASKSET

    L = []
    w = L.append
    w("# Pre-registration: kernel agent (second version)")
    w("")
    w(f"This replaces the first pre-registration (commit `{FIRST}`) before any agent episode has run. The task set is "
      "smaller, the GPU work moves to an L4, and the model runs under a subscription instead of a metered API, all to fit "
      "the budget. The pass rule, the timing protocol, the hidden-shape seed and the per-episode limits are unchanged. "
      "From here on nothing listed below changes; the seed file is published only after the last run.")
    w("")
    w(f"## Changes from `{FIRST}`")
    w("")
    w("| | First version | This version |")
    w("| --- | --- | --- |")
    w("| Tasks | 33 | 15, by the rule below |")
    w("| GPU | RTX 4090 on a rented host | L4 (same Ada generation, sm_89) in a Modal Sandbox |")
    w("| Model cost | metered tokens, $1.00 cap per episode | subscription, logged as $0; the token cap does not apply |")
    w("| Runs | main run, 3 ablations, best-of-3 | a smoke test on `kb19_relu` (outside the set, not reported as a result), then the 15 tasks once each |")
    w("| Visible-shape false passes | an ablation with its own episodes | re-grading every final kernel with only the visible case; no new episodes |")
    w("| Search and integration (stop point C) | planned | not run |")
    w("")
    w("## Unchanged")
    w("")
    w(f"- Hidden-shape seed: SHA-256 of the seed file (64 hex characters and a newline) `{a.seed_sha256}`, as in `{FIRST}`. It stays on "
      "the machine that runs the MCP server and plans the cases; GPU sandboxes receive the planned cases, never the seed.")
    w("- Pass rule, tolerances, case counts: `agent/verifier.py`, as below.")
    w("- Timing protocol: `agent/timing.py`, byte-identical to the first version (same SHA-256).")
    w("- Per-episode limits: 30 tool calls, counting every tool and enforced by the tool server, and 25 minutes.")
    w("")
    w("## Frozen files")
    w("")
    w("| File | SHA-256 |")
    w("| --- | --- |")
    for p in FROZEN:
        w(f"| `{p}` | `{sha(p)}` |")
    w("")
    w(f"## Tasks ({len(TASKSET)})")
    w("")
    w(f"Rule (`agent/taskset.py`): the 30 KernelBench level 1 tasks (commit `{KB_COMMIT}`) in `agent/tasks.py` are grouped by their "
      f"KernelBench section ({', '.join(GROUPS)}); in each group the {PER_GROUP} tasks with the smallest SHA-256 of the task id are "
      "taken, plus stride's 3 operators. The rule depends on nothing about difficulty.")
    w("")
    w("| Task | Source | Visible (timed) dims | Timed dtype | Checked dtypes | Hidden ranges (lo-hi/multiple) |")
    w("| --- | --- | --- | --- | --- | --- |")
    for tid in TASKSET:
        t = BY_ID[tid]
        hid = ", ".join(f"{k} {v[0]}-{v[1]}" + (f"/{v[2]}" if v[2] != 1 else "") for k, v in t.hidden.items())
        dims = ", ".join(f"{k}={v}" for k, v in t.dims.items())
        w(f"| `{t.id}` | `{t.source}` | {dims} | {t.primary} | {', '.join(t.dtypes)} | {hid} |")
    w("")
    w("## Cases per check")
    w("")
    w(f"- 1 visible case, {verifier.N_HIDDEN} hidden cases and the task's fixed edge cases (in `agent/tasks.py`), each run "
      f"{verifier.REPS} times with fresh random inputs.")
    w("- Hidden dims: for task T, `random.Random(int(HMAC-SHA256(seed, 'hidden:' + T)))` draws each dim log-uniformly in its "
      "range, rounded to its multiple; dtypes rotate through the task's list from a seed-chosen offset.")
    w("- Stride operators add 5 invariance cases: 4 target lanes at seed-chosen positions in batches of 4, 16, 37, 64 and "
      "min(129, max) lanes, with shared inputs fixed and, for attention, different page placement. Target lanes must be "
      "bit-identical across all 5.")
    w("")
    w("## Pass rule")
    w("")
    w("Per output, against an FP64 reference computed from the same inputs: canaries intact, no NaN or Inf where the "
      "reference is finite, and `e = max |y - r| / (atol * rms(r) + rtol * |r|) <= max(1, 2 * e_eager)`, where `e_eager` is "
      "PyTorch eager's own error at that dtype. Argmax passes if every index points at a maximal element.")
    w("")
    w("| Output dtype | atol | rtol |")
    w("| --- | --- | --- |")
    for k, (at, rt) in verifier.TOL.items():
        w(f"| {k} | {at:g} | {rt:g} |")
    w("")
    w("A kernel is rejected outright by the static scan (`agent/static_scan.py`) or the runtime guard: any ATen op on a GPU "
      "tensor other than allocation, views and fills inside `run()`, or any GPU kernel launched that is not the kernel "
      "file's own.")
    w("")
    w("## Timing protocol")
    w("")
    w("Only kernels that pass every case are timed, in a separate process, at the visible dims and timed dtype:")
    w("")
    for line in timing.__doc__.strip().splitlines()[2:]:
        w(line)
    w("")
    l4 = verifier.PEAKS["L4"]
    w(f"Constants: {timing.WARMUP} warmup calls, {timing.REPS} timed repetitions, median, {timing.FLUSH_BYTES >> 20} MB flush. "
      "3 timed repetitions, chosen at random per check, are checked against the reference; a mismatch rejects the kernel. "
      "PyTorch eager and torch.compile (default mode, one compile per task) are timed once per task on the same protocol "
      "and GPU, and those medians are the baselines for every speedup. Roofline = max(bytes / "
      f"{l4['bw'] / 1e9:.0f} GB/s, flops / peak), with peak {l4['float32'] / 1e12:.1f} TFLOP/s for FP32 and "
      f"{l4['float16'] / 1e12:.0f} TFLOP/s for FP16/BF16 (L4 data sheet); bytes are the inputs plus outputs once.")
    w("")
    w("## Execution")
    w("")
    w("- Every build, compiler_feedback, check, profile and bench runs in a Modal Sandbox with one L4, 3 CPU cores, 16 GiB of "
      "memory, a wall-time limit and the network blocked; the repo's code is mounted read-only from a volume built from the "
      "commit, and the kernel file under test is the only file a job writes. One sandbox serves a run (the image takes "
      "minutes to start on a GPU host); each tool call is a fresh job in it, the kernel running as an unprivileged user "
      "under the same uid, seccomp and rlimit isolation as before, in a work directory deleted afterwards, and the "
      "comparisons run in a separate process.")
    w("- Compute stops at $25 of sandbox usage, read from the provider's billing before each batch and each episode.")
    w("")
    w("## Agent protocol")
    w("")
    w("- One model, one effort setting for every episode, referred to as model-A, running as a headless coding-agent CLI "
      "with every built-in tool disabled: its only tools are task_statement, write_kernel, read_kernel, build, "
      "compiler_feedback, check, profile, bench and submit. No shell; kernel.py is the only file it can change. The system "
      "prompt is `agent/prompt.py`.")
    w("- The episode's kernel is the submitted one, or kernel.py as it stands when the episode ends; the verdict is the full "
      "verifier run on it after the episode (`agent/episode.py`).")
    w("- Logged per episode: correct, faster than eager, speedups against eager and torch.compile, compile time, registers "
      "and spills, % of roofline, tool calls, turns, tokens, dollars ($0), confidently wrong (submitted, then rejected), "
      "and checks rejected for gaming.")
    w("")
    os.makedirs(os.path.join(ROOT, "docs/agent"), exist_ok=True)
    with open(os.path.join(ROOT, "docs/agent/PREREGISTRATION.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote docs/agent/PREREGISTRATION.md")


if __name__ == "__main__":
    main()
