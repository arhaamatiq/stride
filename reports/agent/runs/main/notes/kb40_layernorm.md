# kb40_layernorm

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.1761 ms; eager 0.4977 ms (2.83x); torch.compile 0.2140 ms (1.22x); 67.5% of roofline.

Episode: 19 tool calls {'check': 4, 'profile': 5, 'read_kernel': 2, 'submit': 1, 'write_kernel': 7}, 20 turns, 325.9 s, stop: completed; 4 checks, 0 rejected for gaming.

Model's notes:

Two-pass split-row LayerNorm in Triton. Kernel 1 handles 4096-element chunks per row and writes each chunk's mean and M2 (a local two-pass, so it stays accurate in fp32). Kernel 2 merges the chunk partials with Chan's formula, then normalizes and applies the affine transform in reversed chunk order, so the second read of x mostly hits L2. The partials buffer is cached across calls.
Tried: a single persistent kernel with an atomic grid barrier (GPU time about 95 us but the same about 165 us wall time, plus a deadlock risk), and 2048-element chunks with 8 blocks per SM (no change). Reversing the order helped: 193 -> about 165 us.
Next: find out why wall time stays about 60 us above kernel time (possibly writing back dirty L2 lines left by the flush, or launch overhead). Try a CUDA version with vectorized 128-bit loads and fewer launches.
