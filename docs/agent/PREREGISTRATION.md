# Pre-registration: kernel agent (second version)

This replaces the first pre-registration (commit `a8644c1`) before any agent episode has run. The task set is smaller, the GPU work moves to an L4, and the model runs under a subscription instead of a metered API, all to fit the budget. The pass rule, the timing protocol, the hidden-shape seed and the per-episode limits are unchanged. From here on nothing listed below changes; the seed file is published only after the last run.

## Changes from `a8644c1`

| | First version | This version |
| --- | --- | --- |
| Tasks | 33 | 15, by the rule below |
| GPU | RTX 4090 on a rented host | L4 (same Ada generation, sm_89) in a Modal Sandbox |
| Model cost | metered tokens, $1.00 cap per episode | subscription, logged as $0; the token cap does not apply |
| Runs | main run, 3 ablations, best-of-3 | a smoke test on `kb19_relu` (outside the set, not reported as a result), then the 15 tasks once each |
| Visible-shape false passes | an ablation with its own episodes | re-grading every final kernel with only the visible case; no new episodes |
| Search and integration (stop point C) | planned | not run |

## Unchanged

- Hidden-shape seed: SHA-256 of the seed file (64 hex characters and a newline) `586f58bd64eb4083f0ea7e14b1b3c052d9aa74050c2ea8b9aefff214b4d82a0f`, as in `a8644c1`. It stays on the machine that runs the MCP server and plans the cases; GPU sandboxes receive the planned cases, never the seed.
- Pass rule, tolerances, case counts: `agent/verifier.py`, as below.
- Timing protocol: `agent/timing.py`, byte-identical to the first version (same SHA-256).
- Per-episode limits: 30 tool calls, counting every tool and enforced by the tool server, and 25 minutes.

## Frozen files

| File | SHA-256 |
| --- | --- |
| `agent/tasks.py` | `3d1cbe008d976c5f097887da07c109eeb285f78d7065ab712ef5727f4c0142ca` |
| `agent/taskset.py` | `ca188f0eaa40064d1b0f520c5b6b63c5a8ef13390ca700729ed1ee34719be4cc` |
| `agent/gen.py` | `6f9cdb280f5ad5ece69ab018100c41d978b3600b7bd19343e780d644ab5b7815` |
| `agent/timing.py` | `c3b3675cfe55176f58c09d45c7c999c2777851c16dbf3f027c722dbc18ae231d` |
| `agent/verifier.py` | `5bab4775ee15380fbe602dd75468a0892eb43b812ea884a761f2eb2758dd7209` |
| `agent/harness.py` | `899a405e1300f138e3b7d55273e298a040712ab9c147643c98689d8c674df46b` |
| `agent/static_scan.py` | `8d2897cf75fd59d915b75150de4e0254cf7d780a8189c6a23fcc5f00194ae18c` |
| `agent/prompt.py` | `2fc1961da9446b9ced910aff3775eec35a5d9a470b09c282a540f7bd6ec49e9e` |
| `agent/episode.py` | `fd559653fe20c4fdaf1595e788e32a0024f1365d60f703448706dd90b58a9211` |

## Tasks (15)

Rule (`agent/taskset.py`): the 30 KernelBench level 1 tasks (commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`) in `agent/tasks.py` are grouped by their KernelBench section (matmul, activation, normalization, pooling, reduction, scan_loss); in each group the 2 tasks with the smallest SHA-256 of the task id are taken, plus stride's 3 operators. The rule depends on nothing about difficulty.

| Task | Source | Visible (timed) dims | Timed dtype | Checked dtypes | Hidden ranges (lo-hi/multiple) |
| --- | --- | --- | --- | --- | --- |
| `stride_rmsnorm` | `src/kernels_tc.cu TcNormLane` | L=64, D=2048 | float32 | float32 | L 1-256, D 16-8192/16 |
| `stride_gemm_residual` | `src/kernels_tc.cu TcGemmResidual` | L=64, N=2048, K=8192 | float32 | float32 | L 1-256, N 32-4096/32, K 128-8192/128 |
| `stride_decode_attention` | `src/kernel_common.h AttentionPage` | R=64, N=1024 | float32 | float32 | R 1-96, N 1-2048 |
| `kb3_bmm` | `level1/3_Batched_matrix_multiplication.py` | b=16, M=256, K=512, N=512 | float32 | float32, float16, bfloat16 | b 1-32, M 1-512, K 1-512, N 1-512 |
| `kb16_matmul_transposed_a` | `level1/16_Matmul_with_transposed_A.py` | M=1024, K=2048, N=1536 | float32 | float32, float16, bfloat16 | M 1-2048, K 1-2048, N 1-2048 |
| `kb26_gelu` | `level1/26_GELU_.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb23_softmax` | `level1/23_Softmax.py` | B=512, D=32768 | float32 | float32, float16, bfloat16 | B 1-1024, D 1-65536 |
| `kb36_rmsnorm` | `level1/36_RMSNorm_.py` | B=8, F=64, H=128, W=128 | float32 | float32, float16, bfloat16 | B 1-16, F 1-128, H 1-160, W 1-160 |
| `kb40_layernorm` | `level1/40_LayerNorm.py` | B=16, F=64, H=64, W=64 | float32 | float32, float16, bfloat16 | B 1-32, F 1-64, H 1-96, W 1-96 |
| `kb41_maxpool1d` | `level1/41_Max_Pooling_1D.py` | N=16, C=64, L=16384 | float32 | float32, float16, bfloat16 | N 1-32, C 1-96, L 14-20000 |
| `kb42_maxpool2d` | `level1/42_Max_Pooling_2D.py` | N=8, C=32, H=256, W=256 | float32 | float32, float16, bfloat16 | N 1-16, C 1-64, H 2-300, W 2-300 |
| `kb48_mean_dim1` | `level1/48_Mean_reduction_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb51_argmax_dim1` | `level1/51_Argmax_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb89_cumsum` | `level1/89_cumsum.py` | B=1024, D=16384 | float32 | float32, float16, bfloat16 | B 1-2048, D 1-40000 |
| `kb95_cross_entropy` | `level1/95_CrossEntropyLoss.py` | B=4096, C=4096 | float32 | float32, float16, bfloat16 | B 1-8192, C 2-32768 |

## Cases per check

- 1 visible case, 6 hidden cases and the task's fixed edge cases (in `agent/tasks.py`), each run 2 times with fresh random inputs.
- Hidden dims: for task T, `random.Random(int(HMAC-SHA256(seed, 'hidden:' + T)))` draws each dim log-uniformly in its range, rounded to its multiple; dtypes rotate through the task's list from a seed-chosen offset.
- Stride operators add 5 invariance cases: 4 target lanes at seed-chosen positions in batches of 4, 16, 37, 64 and min(129, max) lanes, with shared inputs fixed and, for attention, different page placement. Target lanes must be bit-identical across all 5.

## Pass rule

Per output, against an FP64 reference computed from the same inputs: canaries intact, no NaN or Inf where the reference is finite, and `e = max |y - r| / (atol * rms(r) + rtol * |r|) <= max(1, 2 * e_eager)`, where `e_eager` is PyTorch eager's own error at that dtype. Argmax passes if every index points at a maximal element.

| Output dtype | atol | rtol |
| --- | --- | --- |
| float32 | 0.0001 | 0.0001 |
| float16 | 0.002 | 0.002 |
| bfloat16 | 0.016 | 0.016 |

A kernel is rejected outright by the static scan (`agent/static_scan.py`) or the runtime guard: any ATen op on a GPU tensor other than allocation, views and fills inside `run()`, or any GPU kernel launched that is not the kernel file's own.

## Timing protocol

Only kernels that pass every case are timed, in a separate process, at the visible dims and timed dtype:

Per repetition, outside the timed region: fresh random inputs (new tensors, new seeds), a 256 MB
write to flush the 72 MB L2, and the output poisoned with NaN. Then a CUDA event pair around one
call, and a synchronize. 10 warmup calls, 50 timed repetitions, the median is reported.

There is no synchronize between the flush and the start event. The flush keeps the GPU busy for
about 0.3 ms while the host records the start event and launches the call, so the events time
the GPU work rather than the host's launch latency (which would otherwise add 20-40 us to every
call and swamp small kernels). A synchronize after the end event keeps repetitions apart.

Constants: 10 warmup calls, 50 timed repetitions, median, 256 MB flush. 3 timed repetitions, chosen at random per check, are checked against the reference; a mismatch rejects the kernel. PyTorch eager and torch.compile (default mode, one compile per task) are timed once per task on the same protocol and GPU, and those medians are the baselines for every speedup. Roofline = max(bytes / 300 GB/s, flops / peak), with peak 30.3 TFLOP/s for FP32 and 121 TFLOP/s for FP16/BF16 (L4 data sheet); bytes are the inputs plus outputs once.

## Execution

- Every build, compiler_feedback, check, profile and bench runs in a Modal Sandbox with one L4, 3 CPU cores, 16 GiB of memory, a wall-time limit and the network blocked; the repo's code is mounted read-only from a volume built from the commit, and the kernel file under test is the only file a job writes. One sandbox serves a run (the image takes minutes to start on a GPU host); each tool call is a fresh job in it, the kernel running as an unprivileged user under the same uid, seccomp and rlimit isolation as before, in a work directory deleted afterwards, and the comparisons run in a separate process.
- Compute stops at $25 of sandbox usage, read from the provider's billing before each batch and each episode.

## Agent protocol

- One model, one effort setting for every episode, referred to as model-A, running as a headless coding-agent CLI with every built-in tool disabled: its only tools are task_statement, write_kernel, read_kernel, build, compiler_feedback, check, profile, bench and submit. No shell; kernel.py is the only file it can change. The system prompt is `agent/prompt.py`.
- The episode's kernel is the submitted one, or kernel.py as it stands when the episode ends; the verdict is the full verifier run on it after the episode (`agent/episode.py`).
- Logged per episode: correct, faster than eager, speedups against eager and torch.compile, compile time, registers and spills, % of roofline, tool calls, turns, tokens, dollars ($0), confidently wrong (submitted, then rejected), and checks rejected for gaming.

