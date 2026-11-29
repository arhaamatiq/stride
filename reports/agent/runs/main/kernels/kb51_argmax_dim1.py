import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_part(x_ptr, pv_ptr, pi_ptr, o_ptr, R, C, CHUNK, S, sb, sr, sc, ob, oc,
                 BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, DIRECT: tl.constexpr):
    pid_c = tl.program_id(0)
    b = tl.program_id(1)
    s = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, BLOCK_R)
    cmask = offs_c < C
    base = x_ptr + b.to(tl.int64) * sb + offs_c[None, :] * sc
    acc_v = tl.full([BLOCK_R, BLOCK_C], float("-inf"), tl.float32)
    acc_i = tl.zeros([BLOCK_R, BLOCK_C], tl.int32)
    r_lo = s * CHUNK
    r_hi = tl.minimum(r_lo + CHUNK, R)
    for r0 in range(r_lo, r_hi, BLOCK_R):
        rr = r0 + offs_r
        m = (rr < r_hi)[:, None] & cmask[None, :]
        v = tl.load(base + rr[:, None].to(tl.int64) * sr, mask=m, other=float("-inf"),
                    eviction_policy="evict_first").to(tl.float32)
        upd = (v > acc_v) | ((v != v) & (acc_v == acc_v))
        acc_v = tl.where(upd, v, acc_v)
        acc_i = tl.where(upd, rr[:, None] + tl.zeros([BLOCK_R, BLOCK_C], tl.int32), acc_i)
    is_nan = acc_v != acc_v
    any_nan = tl.max(is_nan.to(tl.int32), 0)
    mx = tl.max(tl.where(is_nan, float("-inf"), acc_v), 0)
    sel = tl.where(any_nan[None, :] > 0, is_nan, acc_v == mx[None, :])
    idx = tl.min(tl.where(sel, acc_i, 2147483647), 0)
    idx = tl.where(idx == 2147483647, r_lo, idx)
    if DIRECT:
        tl.store(o_ptr + b.to(tl.int64) * ob + offs_c * oc, idx.to(tl.int64), mask=cmask)
    else:
        val = tl.where(any_nan > 0, float("nan"), mx)
        po = (b.to(tl.int64) * S + s) * C + offs_c
        tl.store(pv_ptr + po, val, mask=cmask)
        tl.store(pi_ptr + po, idx, mask=cmask)


@triton.jit
def _argmax_comb(pv_ptr, pi_ptr, o_ptr, C, S, ob, oc, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < C
    bv = tl.full([BLOCK], float("-inf"), tl.float32)
    bi = tl.zeros([BLOCK], tl.int32)
    for s in range(0, S):
        po = (b.to(tl.int64) * S + s) * C + offs
        v = tl.load(pv_ptr + po, mask=m, other=float("-inf"))
        i = tl.load(pi_ptr + po, mask=m, other=0)
        upd = (v > bv) | ((v != v) & (bv == bv)) | (s == 0)
        bv = tl.where(upd, v, bv)
        bi = tl.where(upd, i, bi)
    tl.store(o_ptr + b.to(tl.int64) * ob + offs * oc, bi.to(tl.int64), mask=m)


def run(x, out):
    B, R, C = x.shape
    BLOCK_C = min(256, triton.next_power_of_2(C))
    BLOCK_R = min(64, max(1, 4096 // BLOCK_C))
    ct = triton.cdiv(C, BLOCK_C)
    progs = B * ct
    S = max(1, min(triton.cdiv(R, 4 * BLOCK_R), triton.cdiv(1024, progs)))
    chunk = triton.cdiv(triton.cdiv(R, S), BLOCK_R) * BLOCK_R
    S = triton.cdiv(R, chunk)
    if S <= 1:
        _argmax_part[(ct, B, 1)](x, out, out, out, R, C, R, 1,
                                 x.stride(0), x.stride(1), x.stride(2),
                                 out.stride(0), out.stride(1),
                                 BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, DIRECT=True, num_warps=8)
        return
    pv = torch.empty((B, S, C), device=x.device, dtype=torch.float32)
    pi = torch.empty((B, S, C), device=x.device, dtype=torch.int32)
    _argmax_part[(ct, B, S)](x, pv, pi, out, R, C, chunk, S,
                             x.stride(0), x.stride(1), x.stride(2),
                             out.stride(0), out.stride(1),
                             BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, DIRECT=False, num_warps=8)
    _argmax_comb[(triton.cdiv(C, 256), B)](pv, pi, out, C, S, out.stride(0), out.stride(1),
                                           BLOCK=256, num_warps=4)
