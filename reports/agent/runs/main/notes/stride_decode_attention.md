# stride_decode_attention

Verdict: correct (15/15 cases).
Timing on NVIDIA L4: 0.3983 ms; eager 6.5147 ms (16.35x); torch.compile 3.0157 ms (7.57x); 113.2% of roofline.

Episode: 18 tool calls {'bench': 1, 'build': 3, 'check': 3, 'profile': 3, 'read_kernel': 1, 'submit': 1, 'task_statement': 1, 'write_kernel': 5}, 19 turns, 307.8 s, stop: completed; 3 checks, 0 rejected for gaming.

Model's notes:

Split-KV paged decode attention in Triton. Each program handles one (row, KV head) pair and its 4 query heads over a fixed chunk of 4 pages (256 tokens) with an online softmax; a second kernel combines the chunks in a fixed order. The split depends only on the row's own length, which keeps results bit-identical across batches.
To keep FP32 accuracy on bf16 tensor cores, Q and P are each split exactly into hi/mid/lo bf16 parts, giving 3 tl.dot calls per product (M padded to 16). This moved the kernel from compute-bound (0.63 ms with FP32 broadcast-reduce) to about 95% of DRAM peak under ncu (~265 us kernel time).
Check passes 15/15 at 0.396 ms (16.5x eager, 7.6x torch.compile). Next I would try: fusing the combine step via a last-block reduction, tuning the pages-per-split value for length imbalance, and cutting host and launch overhead.
