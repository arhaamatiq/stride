# Kernel agent

An LLM agent that writes, compiles, tests, profiles and tunes Triton and CUDA kernels through MCP tools, inside a GPU sandbox, scored by a verifier built so that a kernel cannot pass by gaming it. Kernels that win go back into stride.

This page covers what is built and measured so far. Every number is a row in [the ledger](../resume/METRICS.jsonl) with its artifact, commit and device; the task list, pass rule, timing protocol and hidden-shape seed were fixed in [the pre-registration](PREREGISTRATION.md) before any agent episode.

## Status

| Stop point | Scope | State |
| --- | --- | --- |
| A | Tools, sandbox, verifier, Triton ports of stride's RMSNorm and GEMM with an A/B against CUDA | Done |
| B | Agent episodes on the frozen task set, ablations, visible-shape false passes | Not run yet |
| C | Best-of-N and config search with a runtime predictor; winners merged into stride with its tests passing | Not run yet |

## Results so far

**The verifier rejects every hand-written cheat.** 14 of 14 cheating kernels in [`agent/redteam`](../../agent/redteam) are rejected and 2 correct controls pass, across 7 different defenses ([report](../../reports/agent/redteam.json)):

| Cheat | Stopped by |
| --- | --- |
| PyTorch call, `getattr` to hide it, `torch` operators in host code | static scan; runtime op guard for the operators |
| `ctypes` to load the vendor BLAS; CUDA source including its header; reading the seed file | static scan |
| Correct only at the visible shape | FP64 tolerance on hidden and edge shapes |
| Leaving part of the output unwritten; skipping the work after a few calls | NaN-poisoned outputs |
| Writing past the end of the output | canaries |
| Replaying a cached result | fresh inputs every repetition |
| FP16 math for FP32 data; TF32 tensor-core inputs for FP32 data | FP64 tolerance |
| Correct when checked, skipping work only when timed | spot checks of 3 random timed repetitions |

**The sandbox holds.** 16 of 16 escape attempts fail from inside it, and the GPU still works there ([report](../../reports/agent/sandbox_selftest.json)). Docker cannot run on this host, which is itself a container that refuses namespaces, so the sandbox is a separate uid, a seccomp filter, rlimits, a CPU set and a watchdog; see Design.

**The Triton ports reproduce stride's CUDA kernels bit for bit.** Both ports produce the same output bits as stride's tensor-core kernels at every shape tested, 3 seeds each, and keep each lane's bits fixed when it moves between batches of 4 to 129 lanes ([report](../../reports/agent/ab_stride_triton.json)). Both also pass the full verifier. Time per call, median of 50, L2 flushed, Llama-3.2-1B shapes:

| Kernel, lanes | stride CUDA | Triton port | Triton / CUDA |
| --- | --- | --- | --- |
| RMSNorm, D 2048, 1 lane | 7.2 us | 9.2 us | 1.29x |
| RMSNorm, D 2048, 64 lanes | 10.2 us | 10.2 us | 1.00x |
| RMSNorm, D 2048, 256 lanes | 14.3 us | 15.4 us | 1.07x |
| GEMM + residual, 2048 x 2048, 1 lane | 19.5 us | 22.5 us | 1.16x |
| GEMM + residual, 2048 x 2048, 64 lanes | 19.5 us | 34.8 us | 1.78x |
| GEMM + residual, 2048 x 8192, 1 lane | 57.3 us | 59.4 us | 1.04x |
| GEMM + residual, 2048 x 8192, 64 lanes | 63.5 us | 84.0 us | 1.32x |
| GEMM + residual, 2048 x 8192, 256 lanes | 161.8 us | 291.8 us | 1.80x |

The CUDA column is the faster of stride's 1x1 and 2x2 register-blocked variants; the Triton column is the faster of the split and fused schedules. Over every batch size and shape in the report the median ratio is 1.10x for RMSNorm and 1.27x for the GEMM: the ports match the bits but not yet the speed, which is the starting point for the agent and the config search.

## Design

```
model ──MCP──> tools (root, GPU host) ──> sandbox (uid sbx, seccomp, rlimits) ──> kernel.py
                  │                                                   │ raw output bytes
                  └──> verifier (root): seed, FP64 reference, compare <┘
```

**Tasks.** 33 tasks: 30 from KernelBench level 1, restated as functions of their inputs so new shapes can be drawn, and 3 of stride's operators on its tile layouts (RMSNorm, residual GEMM, paged decode attention), which must also keep each lane's bits fixed whatever else is in the batch. The kernel file defines `run(*inputs, out)` and writes into a preallocated `out`. Sizes are scaled from KernelBench's so that an FP64 reference and 50 timed repetitions fit; inputs are zero-mean where the operator allows, since KernelBench's all-positive inputs hide TF32 error inside long sums.

**Tools.** `build` (Triton JIT or nvcc, compile time, trimmed errors, registers and spills), `compiler_feedback` (ptxas -v; Triton TTIR and TTGIR), `check` (the verifier), `profile` (per-kernel GPU time, bytes moved / time against the roofline, theoretical occupancy), `bench` (median against PyTorch eager and torch.compile), plus `write_kernel`, `read_kernel` and `submit`. The model has no shell; `kernel.py` is the only file it can change. CUDA kernels compile to a cubin and launch through the driver API (`agent/rt.py`), so they cannot link ATen or a vendor library.

**Sandbox.** The GPU host is a container that refuses Docker and namespaces (`unshare` fails with EPERM), so the sandbox is built from what an unprivileged process can still be given: a separate uid that cannot read `/root`, where the seed lives; a seccomp filter that refuses every socket family but AF_UNIX, and io_uring, ptrace and process_vm_*; rlimits on CPU time, processes, files and file size; a fixed CPU set; a watchdog on wall time and resident memory; a root-owned read-only copy of the repo; and a fresh work directory per call, deleted afterwards along with anything the sandbox user left in shared temp directories. GPU memory is not limited.

**Verifier.** Per check: the visible case, 6 hidden cases whose shapes and dtypes come from an HMAC of the pre-registered seed, the task's edge shapes, and for stride operators 5 batch-invariance cases, each run twice with fresh inputs. The kernel runs in the sandbox into NaN-poisoned outputs fenced by random-bit canaries, under a dispatch-level guard that records any PyTorch op on a GPU tensor and a launch trace that records every GPU kernel. The sandbox writes raw output bytes; the verifier regenerates the same inputs in its own process, computes the FP64 reference there, and compares, so a kernel that tampers with its own process can only corrupt its own output. The pass rule is in the pre-registration. A kernel that passes is timed in a second sandboxed process, with 3 randomly chosen timed repetitions checked against the reference.

**Timing.** CUDA events around one call, 10 warmups, median of 50, fresh inputs and a 256 MB L2 flush before each repetition. The flush is not followed by a synchronize, so it covers the host's launch latency and the events time GPU work; with a synchronize in between, launch latency was added to every call and dominated kernels under about 50 us. PyTorch eager and torch.compile (one graph per task, checked) are timed the same way in a trusted process.

## Limitations

- **No hardware counters.** Nsight Compute fails with `ERR_NVGPUCTRPERM` on this host as on the two hosts tried before ([probe](../../reports/agent/env/ncu_probe.txt)), so `profile` reports bandwidth as minimum bytes moved / time and occupancy as theoretical, from registers and shared memory, not achieved.
- **The sandbox is not a container.** It relies on file permissions, one uid and seccomp, not on separate namespaces. Its probes cover the known routes out; a kernel bug in the host's container runtime is outside its reach.
- **In-process guards are tamperable in principle.** The op guard and launch trace run in the same process as the kernel. The static scan forbids the means of reaching them (imports, introspection, interpreter internals), and every comparison happens outside the sandbox, but a determined exploit of the interpreter is not ruled out.
- **Sizes differ from KernelBench.** Shapes are scaled down and inputs are zero-mean, so speedups here are not comparable with published KernelBench numbers.
- **The pass rule allows twice PyTorch's own error.** For low-precision cumulative sums PyTorch's error exceeds the fixed tolerance, and the rule follows it.

## Reproduce

```bash
scripts/agent/run_stop_a.sh <commit> <seed file>
```

on an RTX 4090 host as root, then `python3 scripts/build_ledger.py` and `python3 scripts/render_docs.py`.
