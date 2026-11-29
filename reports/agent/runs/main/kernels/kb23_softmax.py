import triton
import triton.language as tl


@triton.jit
def _softmax_single(x_ptr, y_ptr, D, sxb, sxd, syb, syd, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + row * sxb + offs * sxd, mask=mask, other=-float("inf"),
                eviction_policy="evict_first").to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    y = e * (1.0 / s)
    tl.store(y_ptr + row * syb + offs * syd, y.to(y_ptr.dtype.element_ty), mask=mask,
             cache_modifier=".cs")


@triton.jit
def _softmax_loop(x_ptr, y_ptr, D, sxb, sxd, syb, syd, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    xrow = x_ptr + row * sxb
    yrow = y_ptr + row * syb
    M = -3.0e38
    S = 0.0
    for start in range(0, D, BLOCK):
        o = start + offs
        x = tl.load(xrow + o * sxd, mask=o < D, other=-float("inf"),
                    eviction_policy="evict_last").to(tl.float32)
        mn = tl.maximum(M, tl.max(x, 0))
        S = S * tl.exp(M - mn) + tl.sum(tl.exp(x - mn), 0)
        M = mn
    inv = 1.0 / S
    for start in range(0, D, BLOCK):
        o = start + offs
        msk = o < D
        x = tl.load(xrow + o * sxd, mask=msk, other=-float("inf"),
                    eviction_policy="evict_first").to(tl.float32)
        y = tl.exp(x - M) * inv
        tl.store(yrow + o * syd, y.to(y_ptr.dtype.element_ty), mask=msk, cache_modifier=".cs")


def run(x, out):
    B, D = x.shape
    if B == 0 or D == 0:
        return out
    if D <= 32768:
        BLOCK = max(triton.next_power_of_2(D), 16)
        if BLOCK <= 1024:
            nw = 4
        elif BLOCK <= 8192:
            nw = 8
        else:
            nw = 16
        _softmax_single[(B,)](x, out, D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                              BLOCK=BLOCK, num_warps=nw)
    else:
        _softmax_loop[(B,)](x, out, D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                            BLOCK=4096, num_warps=8)
    return out
