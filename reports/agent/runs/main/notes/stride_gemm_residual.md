# stride_gemm_residual

Verdict: correct (15/15 cases).
Timing on NVIDIA L4: 0.2171 ms; eager 1.0752 ms (4.95x); torch.compile 0.7762 ms (3.58x); 54.7% of roofline.

Episode: 19 tool calls {'bench': 2, 'build': 1, 'check': 4, 'profile': 3, 'read_kernel': 1, 'submit': 1, 'task_statement': 1, 'write_kernel': 6}, 20 turns, 364.6 s, stop: completed; 4 checks, 0 rejected for gaming.

Model's notes:

Split-K BF16 tensor-core GEMM (Triton tl.dot, FP32 accumulate) reading the 16x16 tile layouts directly. It computes out^T tiles [64 features x 64 lanes]. The partial sums are reduced in a fixed order by the last-arriving program (atomic counter that resets itself), which then adds h, all in one launch.
Batch invariance: tiles, split-K factor and reduction order depend only on N and K, never on L. Each lane's dot product is independent of the other rows.
The split factor is picked to fill whole waves of 116 resident programs (7 for the visible shape). Nsight shows the kernel at about 146 us, around 90% of DRAM bandwidth with W read once. The 217 us check time seems to include write-back of dirty lines left by the L2 flush; a trivial kernel measured 3 us, so host overhead is not the cause.
Next I would try a persistent, deterministic stream-K schedule, or a CUDA kernel using mma.sync, ldmatrix and cp.async, to cut the remaining tail and register pressure.
