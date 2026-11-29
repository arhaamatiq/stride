# kb42_maxpool2d

Verdict: correct (10/10 cases).
Timing on NVIDIA L4: 0.5755 ms; eager 1.1162 ms (1.94x); torch.compile 0.5816 ms (1.01x); 77.4% of roofline.

Episode: 11 tool calls {'bench': 3, 'check': 2, 'profile': 1, 'submit': 1, 'write_kernel': 4}, 12 turns, 149.3 s, stop: completed; 2 checks, 0 rejected for gaming.

Model's notes:

2D-tiled Triton max-pool (k=4, s=1, p=1): each program does a BH x BW output tile (BW = full padded row up to 256, 4096 elements per tile) of one (n,c) plane, using 16 masked shifted loads with -inf padding and an fp32 max. Neighbouring loads that overlap are served from L1/L2.
Tried: 16x64 tiles (0.588 ms), 8x256 (0.579), 16x256 (0.576). A row-streaming version with a rolling horizontal max was slower (0.639 ms) because it was latency-bound.
Nsight shows about 90% of DRAM peak, so not much speed is left. Next I would try aligned or vectorised stores (WO=255 misaligns rows) and a persistent grid.
