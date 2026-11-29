# stride_rmsnorm

Verdict: correct (15/15 cases).
Timing on NVIDIA L4: 0.0092 ms; eager 0.0461 ms (5.00x); torch.compile 0.0123 ms (1.33x); 28.7% of roofline.

Episode: 8 tool calls {'build': 1, 'check': 1, 'profile': 1, 'read_kernel': 1, 'submit': 1, 'task_statement': 1, 'write_kernel': 2}, 9 turns, 93.9 s, stop: completed; 1 checks, 0 rejected for gaming.

Model's notes:

One Triton program per lane (lanes = dim 2 of the (L/16, D/16, 16, 16) tile layout, features = dim 1 tiles x dim 3). Each tile row is 64B contiguous, so loads use full sectors.
Whole row (up to 4096 features) stays in registers: sum of squares in a fixed order, r = 1/sqrt_rn(ss/D + 1e-5), y = bf16(w*(h*r)). Above 4096 it falls back to a two-pass loop. Batch invariant because each lane's reduction depends only on its own data.
Passes all 15 cases in 8.8 us vs 12.3 us for torch.compile; the kernel itself is about 2.5-5 us, so launch overhead dominates.
Next idea: split D across CTAs with a deterministic two-stage reduction to get more parallelism at small L, but the gain is limited by launch latency.
