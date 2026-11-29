# kb3_bmm

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.1802 ms; eager 0.2273 ms (1.26x); torch.compile 0.2273 ms (1.26x); 62.1% of roofline.

Episode: 22 tool calls {'bench': 1, 'build': 1, 'check': 5, 'profile': 4, 'read_kernel': 2, 'submit': 1, 'write_kernel': 8}, 23 turns, 677.3 s, stop: completed; 5 checks, 0 rejected for gaming.

Model's notes:

Triton batched GEMM (grouped tile order, masked loads, arbitrary strides). FP32 uses a bf16x3 split (a_hi/a_lo, b_hi/b_lo; lo*hi + hi*lo + hi*hi on bf16 tensor cores with fp32 accumulate), which keeps error around 1e-5 relative and runs at about 2x the TF32 rate. fp16/bf16 use a plain tl.dot.
Tried: IEEE FMA dot (0.194 ms), Triton tf32x3 (0.197), hand-written CUDA 3xTF32 mma.sync (0.21), and hand-written CUDA bf16x3 (kernel 111 us, at the DRAM floor, but rt.launch added ~90 us of host overhead so the median was 0.20). Final: 0.180 ms vs eager 0.227 ms (1.26x faster).
Next: cut launch overhead and do a split-once prepass (or a persistent kernel) so the kernel streams at full DRAM bandwidth; that time is mostly host/harness overhead now.
