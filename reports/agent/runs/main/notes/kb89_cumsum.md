# kb89_cumsum

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.6031 ms; eager 0.6472 ms (1.07x); torch.compile 0.6108 ms (1.01x); 74.2% of roofline.

Episode: 10 tool calls {'bench': 2, 'check': 2, 'profile': 1, 'submit': 1, 'write_kernel': 4}, 11 turns, 115.9 s, stop: completed; 2 checks, 0 rejected for gaming.

Model's notes:

Triton row-wise scan: one program per row, loops over 4096-wide chunks, tl.cumsum in fp32 plus a running carry, casts to the output dtype on store; uses strides, skips empty inputs.
Passes 10/10; 0.605 ms (1.07x eager, 1.01x torch.compile). Under Nsight the kernel alone reaches ~92% of DRAM peak, so it is memory-bound.
Tried BLOCK 2048/4096, 4/8 warps, num_stages 2/3: all within ~1%.
Next: a CUDA version using vectorized float4 loads, a warp-shuffle scan and streaming stores (evict-first), to close the gap between kernel time and timed median.
