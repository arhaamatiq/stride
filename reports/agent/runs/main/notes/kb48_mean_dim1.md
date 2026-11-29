# kb48_mean_dim1

Verdict: correct (11/11 cases).
Timing on NVIDIA L4: 0.6804 ms; eager 0.7219 ms (1.06x); torch.compile 0.6687 ms (0.98x); 65.7% of roofline.

Episode: 8 tool calls {'check': 3, 'profile': 1, 'submit': 1, 'write_kernel': 3}, 9 turns, 154.7 s, stop: completed; 3 checks, 0 rejected for gaming.

Model's notes:

Two-pass deterministic mean over dim 1. Pass 1 splits each batch's (R, C) slab into row chunks of about 64K elements. Each program streams its chunk as full-width contiguous rows (BLOCK_C up to 1024) with fp32 accumulation and writes fp32 partials. Pass 2 sums the partials in a fixed order and scales by 1/R. The split count depends only on R and C, so results don't change with batch size. When there is only one split, a single kernel writes straight to out.
Check passed 11/11 cases: 0.680 ms vs 0.722 ms eager and 0.669 ms torch.compile. Nsight shows pass 1 moving data at about 290 GB/s, roughly 97% of DRAM peak. It moved 174 MB against a 134 MB minimum. My unverified guess is that the extra comes from the L2 flush's dirty lines being written back.
Tried first: one program per (batch, 128-column block) looping over all of R. That reached only 59% of roofline because there were too few programs and column-strided access.
Next: merge the final reduction into pass 1 with a last-block atomic counter to save a launch (a few µs).
