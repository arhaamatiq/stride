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

FROZEN = ["agent/tasks.py", "agent/gen.py", "agent/timing.py", "agent/verifier.py", "agent/harness.py", "agent/static_scan.py"]
ABLATION_TASKS = ["kb2_matmul", "kb19_relu", "kb23_softmax", "kb40_layernorm", "kb47_sum_dim1", "kb89_cumsum",
                  "stride_rmsnorm", "stride_gemm_residual"]
BEST_OF_N_TASKS = ["stride_rmsnorm", "stride_gemm_residual", "stride_decode_attention", "kb23_softmax"]


def sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-sha256", required=True)
    a = ap.parse_args()
    from agent import timing, verifier
    from agent.tasks import KB_COMMIT, TASKS

    L = []
    w = L.append
    w("# Pre-registration: kernel agent")
    w("")
    w("Committed before the first agent episode. The task list, the case and tolerance rules, the timing protocol and the "
      "hidden-shape seed are fixed from here on; the SHA-256 values below let anyone check that the files used for the "
      "results are these. The seed file is published only after the last run.")
    w("")
    w("## Hidden-shape seed")
    w("")
    w(f"- SHA-256 of the seed file (64 hex characters and a newline): `{a.seed_sha256}`")
    w("- Kept outside the sandbox: on the GPU host in `/root/private` (mode 600 under a mode-700 `/root`), unreadable by the "
      "sandbox user; see `reports/agent/sandbox_selftest.json`.")
    w("")
    w("## Frozen files")
    w("")
    w("| File | SHA-256 |")
    w("| --- | --- |")
    for p in FROZEN:
        w(f"| `{p}` | `{sha(p)}` |")
    w("")
    w(f"## Tasks ({len(TASKS)})")
    w("")
    w(f"30 problems from KernelBench level 1 at commit `{KB_COMMIT}`, restated as functions of their inputs with sizes scaled "
      "to fit an FP64 reference on one 24 GB GPU, and zero-mean inputs where the operator allows; plus 3 of stride's own "
      "operators on its tile layouts, which must also be bitwise batch-invariant.")
    w("")
    w("| Task | Source | Visible (timed) dims | Timed dtype | Checked dtypes | Hidden ranges (lo, hi, multiple) |")
    w("| --- | --- | --- | --- | --- | --- |")
    for t in TASKS:
        hid = ", ".join(f"{k} {v[0]}-{v[1]}" + (f"/{v[2]}" if v[2] != 1 else "") for k, v in t.hidden.items())
        dims = ", ".join(f"{k}={v}" for k, v in t.dims.items())
        w(f"| `{t.id}` | `{t.source}` | {dims} | {t.primary} | {', '.join(t.dtypes)} | {hid} |")
    w("")
    w("## Cases per check")
    w("")
    w(f"- 1 visible case, {verifier.N_HIDDEN} hidden cases and the task's fixed edge cases (listed in `agent/tasks.py`), "
      f"each run {verifier.REPS} times with fresh random inputs.")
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
    w("Only kernels that pass every case are timed, in a separate sandboxed process, at the visible dims and timed dtype:")
    w("")
    for line in timing.__doc__.strip().splitlines()[2:]:
        w(line)
    w("")
    w(f"Constants: {timing.WARMUP} warmup calls, {timing.REPS} timed repetitions, median, {timing.FLUSH_BYTES >> 20} MB flush. "
      "3 timed repetitions, chosen at random per check, are checked against the reference; a mismatch rejects the kernel. "
      "PyTorch eager and torch.compile (default mode, one compile per task) are timed on the same protocol in a trusted "
      "process. Speedup = baseline median / kernel median. Roofline = max(bytes / 1008 GB/s, flops / peak), with peak "
      "82.6 TFLOP/s for FP32 and 165.2 TFLOP/s for FP16/BF16 (data sheet); bytes are the inputs plus outputs once.")
    w("")
    w("## Agent protocol")
    w("")
    w("- One hosted LLM, one model and one effort setting for every episode; it is referred to as model-A. Dollars are "
      "computed from the token counts the API reports and its list prices.")
    w("- Tools: task_statement, write_kernel, read_kernel, build, compiler_feedback, check, profile, bench, submit. The "
      "model has no shell; kernel.py is the only file it can change.")
    w("- Budget per episode: 30 tool calls, $1.00 of tokens, 25 minutes, whichever comes first. The episode's kernel is "
      "whatever kernel.py holds at the end; the verdict is the full verifier run on it after the episode.")
    w("- Confidently wrong: the model called submit and the final verifier rejects the kernel.")
    w(f"- Run order, stopping when the $60 token budget is spent: (1) main run, all {len(TASKS)} tasks, once each; "
      f"(2) ablations no_profile, no_feedback, visible_only on {', '.join(ABLATION_TASKS)}; (3) best-of-N with N = 3 "
      f"(the main run plus 2 more episodes) on {', '.join(BEST_OF_N_TASKS)}. Whatever does not fit is reported as not run.")
    w("- visible_only: check runs only the visible case; after the episode the full verifier runs anyway, and a false pass "
      "is a kernel the visible-only check accepted and the full verifier rejects.")
    w("")
    os.makedirs(os.path.join(ROOT, "docs/agent"), exist_ok=True)
    with open(os.path.join(ROOT, "docs/agent/PREREGISTRATION.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote docs/agent/PREREGISTRATION.md")


if __name__ == "__main__":
    main()
