# Pre-registration: kernel agent

Committed before the first agent episode. The task list, the case and tolerance rules, the timing protocol and the hidden-shape seed are fixed from here on; the SHA-256 values below let anyone check that the files used for the results are these. The seed file is published only after the last run.

## Hidden-shape seed

- SHA-256 of the seed file (64 hex characters and a newline): `586f58bd64eb4083f0ea7e14b1b3c052d9aa74050c2ea8b9aefff214b4d82a0f`
- Kept outside the sandbox: on the GPU host in `/root/private` (mode 600 under a mode-700 `/root`), unreadable by the sandbox user; see `reports/agent/sandbox_selftest.json`.

## Frozen files

| File | SHA-256 |
| --- | --- |
| `agent/tasks.py` | `3d1cbe008d976c5f097887da07c109eeb285f78d7065ab712ef5727f4c0142ca` |
| `agent/gen.py` | `6f9cdb280f5ad5ece69ab018100c41d978b3600b7bd19343e780d644ab5b7815` |
| `agent/timing.py` | `c3b3675cfe55176f58c09d45c7c999c2777851c16dbf3f027c722dbc18ae231d` |
| `agent/verifier.py` | `1c8013f180f5e7b7f2b62f5bacd84d64b1b512d2b05d5bdbfbc32e9bfb704aeb` |
| `agent/harness.py` | `5a37c2d8836490c9fc56255b799cc56feb3d3d429f6efd51fb708e6f4eb1d78d` |
| `agent/static_scan.py` | `8d2897cf75fd59d915b75150de4e0254cf7d780a8189c6a23fcc5f00194ae18c` |

## Tasks (33)

30 problems from KernelBench level 1 at commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, restated as functions of their inputs with sizes scaled to fit an FP64 reference on one 24 GB GPU, and zero-mean inputs where the operator allows; plus 3 of stride's own operators on its tile layouts, which must also be bitwise batch-invariant.

| Task | Source | Visible (timed) dims | Timed dtype | Checked dtypes | Hidden ranges (lo, hi, multiple) |
| --- | --- | --- | --- | --- | --- |
| `kb1_square_matmul` | `level1/1_Square_matrix_multiplication_.py` | N=2048 | float32 | float32, float16, bfloat16 | N 1-2500 |
| `kb2_matmul` | `level1/2_Standard_matrix_multiplication_.py` | M=1024, K=2048, N=1536 | float32 | float32, float16, bfloat16 | M 1-2048, K 1-2048, N 1-2048 |
| `kb3_bmm` | `level1/3_Batched_matrix_multiplication.py` | b=16, M=256, K=512, N=512 | float32 | float32, float16, bfloat16 | b 1-32, M 1-512, K 1-512, N 1-512 |
| `kb4_matvec` | `level1/4_Matrix_vector_multiplication_.py` | M=1024, K=32768 | float32 | float32, float16, bfloat16 | M 1-2048, K 1-40000 |
| `kb6_matmul_large_k` | `level1/6_Matmul_with_large_K_dimension_.py` | M=256, K=65536, N=256 | float32 | float32, float16, bfloat16 | M 1-300, K 2048-70000, N 1-300 |
| `kb7_matmul_small_k` | `level1/7_Matmul_with_small_K_dimension_.py` | M=4096, K=64, N=4096 | float32 | float32, float16, bfloat16 | M 1-4096, K 1-96, N 1-4096 |
| `kb8_matmul_irregular` | `level1/8_Matmul_with_irregular_shapes_.py` | M=2053, K=1475, N=2961 | float32 | float32, float16, bfloat16 | M 1-2100, K 1-2100, N 1-2100 |
| `kb16_matmul_transposed_a` | `level1/16_Matmul_with_transposed_A.py` | M=1024, K=2048, N=1536 | float32 | float32, float16, bfloat16 | M 1-2048, K 1-2048, N 1-2048 |
| `kb17_matmul_transposed_b` | `level1/17_Matmul_with_transposed_B.py` | M=1024, K=2048, N=1536 | float32 | float32, float16, bfloat16 | M 1-2048, K 1-2048, N 1-2048 |
| `kb19_relu` | `level1/19_ReLU.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb21_sigmoid` | `level1/21_Sigmoid.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb25_swish` | `level1/25_Swish.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb26_gelu` | `level1/26_GELU_.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb88_gelu_tanh` | `level1/88_MinGPTNewGelu.py` | B=4096, D=4096 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-8192 |
| `kb23_softmax` | `level1/23_Softmax.py` | B=512, D=32768 | float32 | float32, float16, bfloat16 | B 1-1024, D 1-65536 |
| `kb24_log_softmax` | `level1/24_LogSoftmax.py` | B=512, D=32768 | float32 | float32, float16, bfloat16 | B 1-1024, D 1-65536 |
| `kb36_rmsnorm` | `level1/36_RMSNorm_.py` | B=8, F=64, H=128, W=128 | float32 | float32, float16, bfloat16 | B 1-16, F 1-128, H 1-160, W 1-160 |
| `kb37_frobenius_norm` | `level1/37_FrobeniusNorm_.py` | B=8, F=64, H=128, W=128 | float32 | float32, float16, bfloat16 | B 1-16, F 1-64, H 1-160, W 1-160 |
| `kb38_l1_norm` | `level1/38_L1Norm_.py` | B=2048, D=8191 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-16384 |
| `kb39_l2_norm` | `level1/39_L2Norm_.py` | B=2048, D=8191 | float32 | float32, float16, bfloat16 | B 1-4096, D 1-16384 |
| `kb40_layernorm` | `level1/40_LayerNorm.py` | B=16, F=64, H=64, W=64 | float32 | float32, float16, bfloat16 | B 1-32, F 1-64, H 1-96, W 1-96 |
| `kb41_maxpool1d` | `level1/41_Max_Pooling_1D.py` | N=16, C=64, L=16384 | float32 | float32, float16, bfloat16 | N 1-32, C 1-96, L 14-20000 |
| `kb42_maxpool2d` | `level1/42_Max_Pooling_2D.py` | N=8, C=32, H=256, W=256 | float32 | float32, float16, bfloat16 | N 1-16, C 1-64, H 2-300, W 2-300 |
| `kb44_avgpool1d` | `level1/44_Average_Pooling_1D.py` | N=16, C=64, L=16384 | float32 | float32, float16, bfloat16 | N 1-32, C 1-96, L 1-20000 |
| `kb47_sum_dim1` | `level1/47_Sum_reduction_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb48_mean_dim1` | `level1/48_Mean_reduction_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb49_max_dim1` | `level1/49_Max_reduction_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb51_argmax_dim1` | `level1/51_Argmax_over_a_dimension.py` | B=32, R=1024, C=1023 | float32 | float32, float16, bfloat16 | B 1-48, R 1-2048, C 1-2048 |
| `kb89_cumsum` | `level1/89_cumsum.py` | B=1024, D=16384 | float32 | float32, float16, bfloat16 | B 1-2048, D 1-40000 |
| `kb95_cross_entropy` | `level1/95_CrossEntropyLoss.py` | B=4096, C=4096 | float32 | float32, float16, bfloat16 | B 1-8192, C 2-32768 |
| `stride_rmsnorm` | `src/kernels_tc.cu TcNormLane` | L=64, D=2048 | float32 | float32 | L 1-256, D 16-8192/16 |
| `stride_gemm_residual` | `src/kernels_tc.cu TcGemmResidual` | L=64, N=2048, K=8192 | float32 | float32 | L 1-256, N 32-4096/32, K 128-8192/128 |
| `stride_decode_attention` | `src/kernel_common.h AttentionPage` | R=64, N=1024 | float32 | float32 | R 1-96, N 1-2048 |

## Cases per check

- 1 visible case, 6 hidden cases and the task's fixed edge cases (listed in `agent/tasks.py`), each run 2 times with fresh random inputs.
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

Only kernels that pass every case are timed, in a separate sandboxed process, at the visible dims and timed dtype:

Per repetition, outside the timed region: fresh random inputs (new tensors, new seeds), a 256 MB
write to flush the 72 MB L2, and the output poisoned with NaN. Then a CUDA event pair around one
call, and a synchronize. 10 warmup calls, 50 timed repetitions, the median is reported.

There is no synchronize between the flush and the start event. The flush keeps the GPU busy for
about 0.3 ms while the host records the start event and launches the call, so the events time
the GPU work rather than the host's launch latency (which would otherwise add 20-40 us to every
call and swamp small kernels). A synchronize after the end event keeps repetitions apart.

Constants: 10 warmup calls, 50 timed repetitions, median, 256 MB flush. 3 timed repetitions, chosen at random per check, are checked against the reference; a mismatch rejects the kernel. PyTorch eager and torch.compile (default mode, one compile per task) are timed on the same protocol in a trusted process. Speedup = baseline median / kernel median. Roofline = max(bytes / 1008 GB/s, flops / peak), with peak 82.6 TFLOP/s for FP32 and 165.2 TFLOP/s for FP16/BF16 (data sheet); bytes are the inputs plus outputs once.

## Agent protocol

- One hosted LLM, one model and one effort setting for every episode; it is referred to as model-A. Dollars are computed from the token counts the API reports and its list prices.
- Tools: task_statement, write_kernel, read_kernel, build, compiler_feedback, check, profile, bench, submit. The model has no shell; kernel.py is the only file it can change.
- Budget per episode: 30 tool calls, $1.00 of tokens, 25 minutes, whichever comes first. The episode's kernel is whatever kernel.py holds at the end; the verdict is the full verifier run on it after the episode.
- Confidently wrong: the model called submit and the final verifier rejects the kernel.
- Run order, stopping when the $60 token budget is spent: (1) main run, all 33 tasks, once each; (2) ablations no_profile, no_feedback, visible_only on kb2_matmul, kb19_relu, kb23_softmax, kb40_layernorm, kb47_sum_dim1, kb89_cumsum, stride_rmsnorm, stride_gemm_residual; (3) best-of-N with N = 3 (the main run plus 2 more episodes) on stride_rmsnorm, stride_gemm_residual, stride_decode_attention, kb23_softmax. Whatever does not fit is reported as not run.
- visible_only: check runs only the visible case; after the episode the full verifier runs anyway, and a false pass is a kernel the visible-only check accepted and the full verifier rejects.

