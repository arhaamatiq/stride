# kb51_argmax_dim1

Verdict: correct (11/11 cases).
Timing on NVIDIA L4: 0.6472 ms; eager 0.7229 ms (1.12x); torch.compile 0.6313 ms (0.98x); 69.2% of roofline.

Episode: 22 tool calls {'bench': 3, 'check': 5, 'profile': 3, 'read_kernel': 1, 'submit': 1, 'write_kernel': 9}, 23 turns, 353.1 s, stop: completed; 5 checks, 0 rejected for gaming.

Model's notes:

Two Triton kernels with a split reduction. Kernel 1 handles one (batch, 256-column tile, chunk of rows) per program and keeps a running max and index in a [16,256] register tile, taking the first index on ties and treating NaN as the maximum. It writes partial (value, index) pairs. Kernel 2 combines the chunks in order. If only one chunk is needed, kernel 1 writes the int64 result directly.
The biggest gain was eviction_policy="evict_first" on the streaming loads: 0.745 -> 0.645 ms. Profiling showed about 25% extra DRAM traffic, which I think is dirty lines from the L2 flush being written back during the kernel. Tile shape (whole 4 KB rows vs 64/256-column tiles) made no difference; 1024 and 2048 target programs timed the same and 464 was a bit slower. Adding .cg to evict_first fails to compile in ptxas.
Result: 0.650 ms, 1.11x eager, 0.97x torch.compile. Next I would try a CUDA kernel with explicit L2 cache hints (ld.global.L1::no_allocate, a createpolicy-based evict_first) or several independent loads per thread.
