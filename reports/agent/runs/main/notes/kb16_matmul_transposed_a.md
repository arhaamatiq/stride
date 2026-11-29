# kb16_matmul_transposed_a

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.4700 ms; eager 0.4198 ms (0.89x); torch.compile 0.4229 ms (0.90x); 45.2% of roofline.

Episode: 26 tool calls {'build': 3, 'check': 9, 'profile': 2, 'read_kernel': 1, 'submit': 1, 'write_kernel': 10}, 27 turns, 805.5 s, stop: completed; 9 checks, 0 rejected for gaming.

Model's notes:

Triton matmul for C = A.T @ B. It reads A as [BK,BM] tiles and uses tl.trans inside tl.dot, with grouped tile ordering and masks for edge shapes. It autotunes over 11 tile configs keyed on shape and dtype. float32 uses input_precision="ieee" (FP32 FMA, needed for accuracy); fp16/bf16 use tensor cores with FP32 accumulate.
Result: passes all 10 cases at about 0.44-0.45 ms on the visible shape, about 0.94x cuBLAS eager (0.42 ms).
Tried and dropped: tf32x3 (0.63 ms); a hand-written CUDA SGEMM with 128x128 tiles and 8x8 per thread, both register-prefetch (0.485 ms) and a 3-stage cp.async pipeline (0.47 ms); split-K with atomics for load balance (0.55 ms); 64x64 tiles for balance (0.556 ms).
Next: warp-tiled SGEMM with a better shared-memory/register layout (2x2 sub-tiles of 4x4) and stream-K to fix the 96-tiles-on-58-SMs imbalance without per-element atomics.
