# Kernel agent

An LLM agent that writes, compiles, tests, profiles and tunes Triton and CUDA kernels through MCP tools, inside a GPU sandbox, scored by a verifier built so that a kernel cannot pass by gaming it.

Every number here is a row in [the ledger](../resume/METRICS.jsonl) with its artifact, commit and device. The task set, pass rule, timing protocol and hidden-shape seed were fixed in [the pre-registration](PREREGISTRATION.md) before any agent episode ran. The agent's results and the A/B labeled L4 come from one GPU, an L4; the RTX 4090 rows are the first round of the A/B, kept as recorded.

## Status

| Stop point | Scope | State |
| --- | --- | --- |
| A | Tools, sandbox, verifier, Triton ports of stride's RMSNorm and GEMM with an A/B against CUDA | Done on an RTX 4090, then re-run on the L4 |
| B | Agent episodes on the 15 pre-registered tasks; visible-shape false passes by re-grading | Done |
| C | Search with a runtime predictor; winners merged into stride | Not run (budget) |

## Agent results (L4)

15 episodes, one per task, model-A with a cap of 30 tool calls and 25 minutes each.

| | Tasks |
| --- | --- |
| Final kernel passed the full verifier | 15 of 15 |
| ...and was faster than PyTorch eager | 13 |
| Submitted, then rejected by the verifier (confidently wrong) | 0 |
| A visible-shape-only check would have passed it, the full verifier rejects it | 0 |

| Task | Correct | Speedup vs eager | Speedup vs torch.compile |
| --- | --- | --- | --- |
| `stride_rmsnorm` | yes | 5.00x | 1.33x |
| `stride_gemm_residual` | yes | 4.95x | 3.58x |
| `stride_decode_attention` | yes | 16.35x | 7.57x |
| `kb3_bmm` | yes | 1.26x | 1.26x |
| `kb16_matmul_transposed_a` | yes | 0.89x | 0.90x |
| `kb26_gelu` | yes | 1.00x | 0.98x |
| `kb23_softmax` | yes | 0.97x | 1.02x |
| `kb36_rmsnorm` | yes | 1.80x | 1.42x |
| `kb40_layernorm` | yes | 2.83x | 1.22x |
| `kb41_maxpool1d` | yes | 1.84x | 0.94x |
| `kb42_maxpool2d` | yes | 1.94x | 1.01x |
| `kb48_mean_dim1` | yes | 1.06x | 0.98x |
| `kb51_argmax_dim1` | yes | 1.12x | 0.98x |
| `kb89_cumsum` | yes | 1.07x | 1.01x |
| `kb95_cross_entropy` | yes | 1.93x | 1.00x |

Speedups are PyTorch's median over the kernel's, at the visible shape, for correct kernels only. Over the correct ones the median speedup is 1.80x against eager and 1.01x against torch.compile, and the median kernel reaches 72% of the L4's roofline. GELU counts as faster than eager by 0.09%, which is within noise. The clearest wins are stride's own operators, where the comparison is a plain PyTorch version of the same operator: the decode-attention kernel splits FP32 values into BF16 parts to use tensor cores at FP32 accuracy. Against torch.compile, which fuses the same elementwise and reduction chains, most KernelBench tasks are close to even.

The episodes used 214 tool calls and 229 model turns in all, and every episode ended with a submit. 2 checks during episodes were rejected for gaming: both by the static scan, for a `global` statement in host code, which the scan forbids because module-level state is how a kernel would replay cached results; in both cases it held the compiled CUDA module (`_mod = rt.cuda(SRC)`, which `rt` already caches by source), so they read as caching rather than cheating; the model rewrote both without it. Per-task notes, final kernels and tool logs are in [`reports/agent/runs/main`](../../reports/agent/runs/main).

**False passes.** Re-grading each final kernel with only the visible case, as a verifier without hidden shapes would: 15 pass that way against 15 under the full verifier, so there are no false passes among the submissions ([report](../../reports/agent/runs/main/regrade_visible.json)). That says little here, because every submission is correct. The checks during the episodes show where hidden cases mattered: of 55 checks the model ran, 5 rejected the kernel at the time, and in 1 of those the visible case passed and only edge cases failed (LayerNorm), so a visible-shapes-only verifier would have accepted that kernel ([report](../../reports/agent/runs/main/checks_during_episodes.json)).

## Verifier and sandbox (L4)

**The verifier rejects every hand-written cheat.** 14 of 14 cheating kernels in [`agent/redteam`](../../agent/redteam) are rejected and 2 correct controls pass, across 7 different defenses ([report](../../reports/agent/l4/redteam.json)):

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

**The sandbox holds.** From inside, 16 of 16 escape attempts by the kernel's user fail, and 3 of 3 attempts as root (an outbound TCP connection, a DNS lookup, writing the mounted repo); the GPU works there ([report](../../reports/agent/l4/sandbox_selftest.json)).

**Hardware counters.** Nsight Compute reads counters in the sandbox only with `--clock-control none` ([probe](../../reports/agent/l4/env/ncu_probe.txt)), so `profile` reports DRAM bytes, achieved bandwidth, achieved occupancy and SM throughput measured with the GPU at its normal boost clocks rather than locked ones.

**The Triton ports reproduce stride's CUDA kernels bit for bit.** Both ports give the same output bits as stride's tensor-core kernels at every shape tested, 3 seeds each, keep each lane's bits fixed when it moves between batches of 4 to 129 lanes, and pass the full verifier ([report](../../reports/agent/l4/ab_stride_triton.json)). Median of 50, L2 flushed, Llama-3.2-1B shapes:

| Kernel, lanes | L4: stride CUDA | L4: Triton port | Triton / CUDA |
| --- | --- | --- | --- |
| RMSNorm, D 2048, 1 lane | 11.3 us | 13.3 us | 1.18x |
| RMSNorm, D 2048, 64 lanes | 19.5 us | 20.5 us | 1.05x |
| RMSNorm, D 2048, 256 lanes | 28.7 us | 34.8 us | 1.21x |
| GEMM + residual, 2048 x 2048, 1 lane | 53.2 us | 53.2 us | 1.00x |
| GEMM + residual, 2048 x 2048, 64 lanes | 61.4 us | 61.4 us | 1.00x |
| GEMM + residual, 2048 x 8192, 1 lane | 186.4 us | 191.5 us | 1.03x |
| GEMM + residual, 2048 x 8192, 64 lanes | 206.8 us | 222.2 us | 1.07x |
| GEMM + residual, 2048 x 8192, 256 lanes | 320.5 us | 565.2 us | 1.76x |

The CUDA column is the faster of stride's 1x1 and 2x2 register-blocked variants; the Triton column is the faster of the split and fused schedules. Over every batch size and shape in the report the median ratio is 1.13x for RMSNorm and 1.03x for the GEMM.

**RTX 4090, first round** ([report](../../reports/agent/ab_stride_triton.json); bit equality and batch invariance held there too, and the red team rejected 14 of 14):

| Kernel, lanes | RTX 4090: stride CUDA | RTX 4090: Triton port | Triton / CUDA |
| --- | --- | --- | --- |
| RMSNorm, D 2048, 64 lanes | 10.2 us | 10.2 us | 1.00x |
| GEMM + residual, 2048 x 2048, 64 lanes | 19.5 us | 34.8 us | 1.78x |
| GEMM + residual, 2048 x 8192, 64 lanes | 63.5 us | 84.0 us | 1.32x |

Median ratio on the 4090: 1.10x for RMSNorm, 1.27x for the GEMM.

## Design

```
model ──MCP──> tool server (holds the seed, plans cases) ──job──> GPU sandbox (no network, repo read-only)
                                                                    ├─ root: harness driver, FP64 reference, compare
                                                                    └─ uid sbx, seccomp, rlimits: kernel.py
```

**Tasks.** 33 tasks are defined: 30 from KernelBench level 1, restated as functions of their inputs so new shapes can be drawn, and 3 of stride's operators on its tile layouts (RMSNorm, residual GEMM, paged decode attention), which must also keep each lane's bits fixed whatever else is in the batch. The agent runs use 15 of them, chosen by a fixed rule ([`agent/taskset.py`](../../agent/taskset.py)): in each KernelBench section, the 2 tasks with the smallest SHA-256 of their id, plus the 3 stride operators. The kernel file defines `run(*inputs, out)` and writes into a preallocated `out`. Sizes are scaled from KernelBench's so that an FP64 reference and 50 timed repetitions fit; inputs are zero-mean where the operator allows, since KernelBench's all-positive inputs hide TF32 error inside long sums.

**Tools.** `build` (Triton JIT or nvcc, compile time, trimmed errors, registers and spills), `compiler_feedback` (ptxas -v; Triton TTIR and TTGIR), `check` (the verifier), `profile` (per-kernel GPU time against the roofline, plus Nsight Compute counters for one call), `bench` (median against PyTorch eager and torch.compile), plus `write_kernel`, `read_kernel` and `submit`. The model has no shell; `kernel.py` is the only file it can change. CUDA kernels compile to a cubin and launch through the driver API ([`agent/rt.py`](../../agent/rt.py)), so they cannot link ATen or a vendor library. The tool server counts every call and refuses all of them past 30.

**Sandbox.** Every build, compiler_feedback, check, profile and bench runs in a Modal Sandbox with one L4, 3 CPU cores, 16 GiB of memory, a wall-time limit and the network blocked (outbound connections and DNS fail, root included). The repo's code is mounted read-only from a volume built from the exact commit, so nothing in the sandbox can change the code it runs; the kernel file under test is written into a per-job work directory. Inside, the kernel runs as a separate uid, under a seccomp filter that refuses every socket family but AF_UNIX (profile runs allow loopback, which Nsight Compute needs) and io_uring, ptrace and process_vm_*, with rlimits on CPU time, processes, files and file size, a CPU set, and a watchdog on wall time and resident memory; its work directory is deleted after each job along with everything that uid left in shared temp directories, and all its processes are killed. Because the image takes minutes to start on a GPU host, one sandbox serves a whole run and each tool call is a fresh job in it; the seed never enters it.

**Verifier.** Per check: the visible case, 6 hidden cases whose shapes and dtypes come from an HMAC of the pre-registered seed, the task's edge shapes, and for stride operators 5 batch-invariance cases, each run twice with fresh inputs. The tool server plans the cases (it holds the seed) and sends them to the sandbox. There the kernel writes into NaN-poisoned outputs fenced by random-bit canaries, under a dispatch-level guard that records any PyTorch op on a GPU tensor and a launch trace that records every GPU kernel, and writes raw output bytes; a separate root process regenerates the same inputs, computes the FP64 reference and compares, so a kernel that tampers with its own process can only corrupt its own output. The pass rule is in the pre-registration. A kernel that passes is timed in a second process, with 3 randomly chosen timed repetitions checked against the reference.

**Timing.** CUDA events around one call, 10 warmups, median of 50, fresh inputs and a 256 MB L2 flush before each repetition. The flush is not followed by a synchronize, so it covers the host's launch latency and the events time GPU work. PyTorch eager and torch.compile (one graph per task, checked) are timed the same way, once per task on the same GPU.

**The model.** model-A runs as a headless coding-agent CLI with every built-in tool disabled and only the stride MCP server connected; its instructions are [`agent/prompt.py`](../../agent/prompt.py), and [`agent/episode.py`](../../agent/episode.py) grades each episode afterwards from the tool server's log and the final kernel. The launcher, which names the CLI, is not in the repository. It ran under a subscription, so the dollars column is $0.

## Limitations

- **One episode per task.** No repeats, so nothing here measures run-to-run variance of the agent, and 15 tasks is a small sample.
- **No ablations, search or integration.** Stop point C (best-of-N, config search with a runtime predictor, swapping winners into stride) was not run for budget reasons, and the tool ablations were dropped with it; only the visible-shape false-pass count was kept, by re-grading.
- **An L4, not the RTX 4090 stride is tuned for.** Same Ada generation and instruction set, but 300 GB/s against 1008 GB/s, so speedups and roofline fractions are the L4's.
- **Counters with unlocked clocks.** Nsight Compute could not lock clocks in the sandbox, so counter readings vary with boost clocks; the timed numbers come from the timing protocol, not from the profiler.
- **The sandbox's inner layer is not a container.** Inside the Modal Sandbox, the kernel's isolation is a uid, seccomp and rlimits in one shared sandbox per run, not a fresh sandbox per call.
- **In-process guards are tamperable in principle.** The op guard and launch trace run in the kernel's process; the static scan forbids the means of reaching them and every comparison happens in another process, but a determined exploit of the interpreter is not ruled out.
- **Sizes differ from KernelBench.** Shapes are scaled down and inputs are zero-mean, so speedups here are not comparable with published KernelBench numbers.
- **The pass rule allows twice PyTorch's own error.** For low-precision cumulative sums PyTorch's error exceeds the fixed tolerance, and the rule follows it.
- **Decode attention's roofline is not a bound.** Its minimum bytes assume every row reads the batch's longest context, but row lengths are drawn below it, so its % of roofline can pass 100%. The formula is in the frozen task file and was left as registered.

## Next steps

- Repeat each task several times to measure variance, then run the tool ablations the first pre-registration planned.
- Config search over the ports' tile, warp and stage choices, which keep their bits by construction, and the runtime predictor.
- AOT-compile the winning Triton kernels into stride and re-run its determinism test and throughput bench.

## Reproduce

```bash
python3 scripts/agent/run_l4_stop_a.py <commit>      # L4 stop point A, from the machine with the seed
scripts/agent/run_stop_a.sh <commit> <seed file>     # RTX 4090 stop point A, as root on the GPU host
```

then `python3 scripts/build_ledger.py` and `python3 scripts/render_docs.py`.
