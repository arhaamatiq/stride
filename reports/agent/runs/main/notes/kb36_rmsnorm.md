# kb36_rmsnorm

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.3123 ms; eager 0.5637 ms (1.80x); torch.compile 0.4444 ms (1.42x); 71.6% of roofline.

Episode: 6 tool calls {'check': 2, 'profile': 1, 'submit': 1, 'write_kernel': 2}, 7 turns, 93.1 s, stop: completed; 2 checks, 0 rejected for gaming.

Model's notes:

The Triton kernel passes check on all 10 cases. At the timed shape it runs in 0.31 ms, against 0.56 ms for PyTorch eager (1.8x faster) and 0.44 ms for torch.compile (1.4x faster). That is about 215 GB/s, 72% of the bandwidth limit.
How it works: each program takes one batch item and one block of H*W positions. When F is 64 or less, it reads all channels for that block in one load, sums the squares in fp32, scales by 1/sqrt(mean + 1e-5) and writes the result. Larger F uses a loop that sums the squares first, then reads the input again to scale and write.
Nsight timed the kernel alone at about 250 us, with DRAM running at 96% of peak. The rest of the 0.31 ms is likely measurement overhead (launch, L2 flush) rather than the kernel.
Tried: switching from 4 warps and 64 columns per block to 8 warps and 128, adding an evict-first hint on loads, and caching the launch settings per shape. None of these changed the time.
Next to try: a persistent grid, or cache hints on the stores.
