# kb26_gelu

Verdict: correct (11/11 cases).
Timing on NVIDIA L4: 0.5878 ms; eager 0.5883 ms (1.00x); torch.compile 0.5775 ms (0.98x); 76.1% of roofline.

Episode: 7 tool calls {'bench': 1, 'check': 2, 'profile': 1, 'submit': 1, 'write_kernel': 2}, 8 turns, 91.2 s, stop: completed; 2 checks, 0 rejected for gaming.

Model's notes:

Flat elementwise Triton kernel: loads x, upcasts to fp32, computes 0.5*x*(1+erf(x/sqrt2)) (exact erf form), casts back to out dtype; 8192 elements per program, 8 warps, int64 offsets, streaming cache hints (.cg load / .cs store).
Passes all 11 check cases (fp32/fp16/bf16, unseen and edge shapes). 0.587 ms at 4096x4096 fp32, same as eager, torch.compile 0.578 ms; Nsight shows the kernel at ~93% of DRAM peak, so it is purely memory-bound.
Tried BLOCK 4096 vs 8192 and evict_first vs cg/cs hints: differences are within noise.
Next: a persistent grid-stride kernel with 128-bit vectorized accesses to shave launch/tail overhead; little headroom remains.
