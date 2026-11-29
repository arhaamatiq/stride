# kb23_softmax

Verdict: correct (11/11 cases).
Timing on NVIDIA L4: 0.5929 ms; eager 0.5745 ms (0.97x); torch.compile 0.6062 ms (1.02x); 75.5% of roofline.

Episode: 10 tool calls {'check': 3, 'profile': 3, 'submit': 1, 'write_kernel': 3}, 11 turns, 159.0 s, stop: completed; 3 checks, 0 rejected for gaming.

Model's notes:

Row-wise softmax in Triton. For D <= 32768 the whole row stays in registers (one program per row, 16 warps): one DRAM read, a max/sum reduction in fp32, and one streaming store. For larger D, a two-pass loop: the first pass computes a running max and sum with an online rescale per chunk (evict_last), and the second pass recomputes exp and writes the output.
Under Nsight Compute the kernel runs in about 435 us at 92% of DRAM peak. The timed median of 0.59 ms includes overhead outside the kernel. The first two-pass version was 0.80 ms; keeping the row in registers removed the second read.
Next I would try spreading one row across several CTAs with a cross-CTA reduction, to keep the memory system busier during each row's reduction phase.
