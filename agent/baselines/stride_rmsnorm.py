# task: stride_rmsnorm
# Hand port of stride's TcNormLane (src/kernels_tc.cu) to Triton, written to reproduce its bits:
# 32 partial sums, partial t covering column tiles t, t+32, ... with one fmaf per element in
# column order, the partials added left to right, r = 1/sqrt(sum/D + eps) with correctly rounded
# division and square root, and round-to-nearest-even to BF16 from the FP32 bit pattern.
# One program per lane, like the CUDA kernel's one block per lane, so a lane's bits cannot
# depend on any other lane.
import torch
import triton
import triton.language as tl

APPLY_TILES = 8  # column tiles per step in the scaling pass (does not change bits)
WARPS = 1


@triton.jit
def _norm_lane(h_ptr, w_ptr, x_ptr, D, eps, CT: tl.constexpr, APPLY: tl.constexpr):
    lane = tl.program_id(0)
    lt = lane // 16
    j = lane % 16
    base = lt * CT * 256 + j * 16
    t = tl.arange(0, 32)
    acc = tl.zeros([32], dtype=tl.float32)
    for k in tl.range(0, CT, 32):
        ct = k + t
        m = ct < CT
        p = h_ptr + base + ct * 256
        for c in tl.static_range(16):
            v = tl.load(p + c, mask=m, other=0.0)
            acc = tl.fma(v, v, acc)
    s = tl.sum(tl.where(t == 0, acc, 0.0), axis=0)
    for i in tl.static_range(1, 32):
        s = s + tl.sum(tl.where(t == i, acc, 0.0), axis=0)
    r = tl.math.div_rn(1.0, tl.sqrt_rn(tl.math.div_rn(s, D.to(tl.float32)) + eps))
    cc = tl.arange(0, 16)
    for k in tl.range(0, CT, APPLY):
        ct = k + tl.arange(0, APPLY)
        m = (ct < CT)[:, None]
        offs = base + ct[:, None] * 256 + cc[None, :]
        v = tl.load(h_ptr + offs, mask=m, other=0.0)
        g = tl.load(w_ptr + ct[:, None] * 16 + cc[None, :], mask=m, other=0.0)
        y = g * (v * r)
        u = y.to(tl.uint32, bitcast=True)
        b = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        tl.store(x_ptr + offs, b.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=m)


def run(h, weight, out, eps=1e-5, lanes=None):
    """h: FP32 [lane tiles, col tiles, 16, 16]; out: BF16, same layout. lanes: rows to compute
    (stride passes its row count; the task computes every lane of every tile)."""
    lt, ct = h.shape[0], h.shape[1]
    n = lanes if lanes is not None else lt * 16
    _norm_lane[(n,)](h, weight, out, ct * 16, eps, CT=ct, APPLY=APPLY_TILES, num_warps=WARPS)
