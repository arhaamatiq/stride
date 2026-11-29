# task: stride_gemm_residual
# Hand port of stride's TcGemmResidual<8, R, LT> (src/kernels_tc.cu) to Triton, written to
# reproduce its bits. The CUDA kernel splits the column tiles into 8 equal chunks, one per warp;
# chunk 0's accumulator starts from h, the others from zero; each chunk chains 16x16x16 BF16
# mma steps over its column tiles in ascending order; the 8 results are added left to right.
# Here a tl.dot over KT column tiles issues the same m16n8k16 steps in ascending k order, so
# each chunk's chain is the same instruction sequence. Two schedules, same bits:
#   SPLIT=1  grid (row blocks, lane blocks, 8 chunks) writes 8 partials; a second kernel adds
#            them left to right. Mirrors the CUDA kernel's 8-way parallelism.
#   SPLIT=0  one program walks the 8 chunks itself and keeps a running sum.
import torch
import triton
import triton.language as tl

SPLIT = 1
BM = 64  # output rows per program (multiple of 16)
BN = 16  # lanes per program (multiple of 16)
KT_MAX = 4  # column tiles per tl.dot; the largest power of two <= KT_MAX dividing the chunk is used
WARPS = 4
STAGES = 3
COMBINE_BLOCK = 1024


@triton.jit
def _tile_offsets(rows, lanes, CT, HT):
    w_row = (rows // 16) * CT * 256 + (rows % 16) * 16
    x_lane = (lanes // 16) * CT * 256 + (lanes % 16) * 16
    h_off = ((lanes[None, :] // 16) * HT + rows[:, None] // 16) * 256 + (lanes[None, :] % 16) * 16 + rows[:, None] % 16
    return w_row, x_lane, h_off


@triton.jit
def _chain(w_ptr, x_ptr, w_row, x_lane, rmask, lmask, ct0, n_tiles, acc, KT: tl.constexpr):
    kk = tl.arange(0, KT * 16)
    k_off = (kk // 16) * 256 + kk % 16
    for ct in range(ct0, ct0 + n_tiles, KT):
        a = tl.load(w_ptr + w_row[:, None] + ct * 256 + k_off[None, :], mask=rmask[:, None], other=0.0)
        b = tl.load(x_ptr + x_lane[None, :] + ct * 256 + k_off[:, None], mask=lmask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _gemm_part(h_ptr, w_ptr, x_ptr, p_ptr, N, LANES, CT, HT, CHUNK, PSTRIDE,
               BM: tl.constexpr, BN: tl.constexpr, KT: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    lanes = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    rmask = rows < N
    lmask = lanes < LANES
    w_row, x_lane, h_off = _tile_offsets(rows, lanes, CT, HT)
    m2 = rmask[:, None] & lmask[None, :]
    acc = tl.load(h_ptr + h_off, mask=m2 & (part == 0), other=0.0)
    acc = _chain(w_ptr, x_ptr, w_row, x_lane, rmask, lmask, part * CHUNK, CHUNK, acc, KT)
    tl.store(p_ptr + part * PSTRIDE + h_off, acc, mask=m2)


@triton.jit
def _gemm_combine(p_ptr, out_ptr, TOTAL, PSTRIDE, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL
    y = tl.load(p_ptr + offs, mask=m)
    for i in tl.static_range(1, 8):
        y = y + tl.load(p_ptr + i * PSTRIDE + offs, mask=m)
    tl.store(out_ptr + offs, y, mask=m)


@triton.jit
def _gemm_fused(h_ptr, w_ptr, x_ptr, out_ptr, N, LANES, CT, HT, CHUNK,
                BM: tl.constexpr, BN: tl.constexpr, KT: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    lanes = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < N
    lmask = lanes < LANES
    w_row, x_lane, h_off = _tile_offsets(rows, lanes, CT, HT)
    m2 = rmask[:, None] & lmask[None, :]
    y = tl.load(h_ptr + h_off, mask=m2, other=0.0)
    y = _chain(w_ptr, x_ptr, w_row, x_lane, rmask, lmask, 0, CHUNK, y, KT)
    for part in range(1, 8):
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        acc = _chain(w_ptr, x_ptr, w_row, x_lane, rmask, lmask, part * CHUNK, CHUNK, acc, KT)
        y = y + acc
    tl.store(out_ptr + h_off, y, mask=m2)


def _kt(chunk, kt_max):
    kt = 1
    while kt * 2 <= kt_max and chunk % (kt * 2) == 0:
        kt *= 2
    return kt


def run(h, w, x, out, scratch=None):
    """h, out: FP32 [lane tiles, N/16, 16, 16]; w: BF16 [N/16, K/16, 16, 16]; x: BF16 [lane tiles, K/16, 16, 16].
    out may be h itself (stride updates h in place)."""
    lt, ht = h.shape[0], h.shape[1]
    ct = x.shape[1]
    n, lanes = ht * 16, lt * 16
    chunk = ct // 8
    kt = _kt(chunk, KT_MAX)
    if SPLIT:
        total = h.numel()
        p = scratch if scratch is not None else torch.empty((8,) + tuple(h.shape), dtype=torch.float32, device=h.device)
        grid = (triton.cdiv(n, BM), triton.cdiv(lanes, BN), 8)
        _gemm_part[grid](h, w, x, p, n, lanes, ct, ht, chunk, total, BM=BM, BN=BN, KT=kt, num_warps=WARPS, num_stages=STAGES)
        _gemm_combine[(triton.cdiv(total, COMBINE_BLOCK),)](p, out, total, total, BLOCK=COMBINE_BLOCK)
    else:
        grid = (triton.cdiv(n, BM), triton.cdiv(lanes, BN))
        _gemm_fused[grid](h, w, x, out, n, lanes, ct, ht, chunk, BM=BM, BN=BN, KT=kt, num_warps=WARPS, num_stages=STAGES)
