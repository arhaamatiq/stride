# kb19_relu

Verdict: correct (11/11 cases).
Timing on NVIDIA L4: 0.5919 ms; eager 0.5888 ms (0.99x); torch.compile 0.5775 ms (0.98x); 75.6% of roofline.

Episode: 8 tool calls {'check': 3, 'submit': 1, 'write_kernel': 4}, 10 turns, 156.3 s, stop: completed; 3 checks, 0 rejected for gaming.

Model's notes:

Flat 1D Triton elementwise ReLU: y = where(x<0, 0, x) (keeps NaN like torch.relu), BLOCK=1024, 4 warps, int64 offsets, masked tail.
Tried BLOCK 4096/8192 with eviction/cache-modifier hints: no difference (~0.59-0.60 ms, ~225 GB/s, the practical DRAM limit, same as eager/compile).
Next: persistent grid-stride loop, which might gain a few percent at most. Assumes out is contiguous.
