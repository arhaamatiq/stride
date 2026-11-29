import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(x_ptr, y_ptr, D, sxb, sxd, syb, syd, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * sxb
    yr = y_ptr + row * syb
    offs = tl.arange(0, BLOCK)
    carry = tl.zeros([1], dtype=tl.float32)
    for start in tl.range(0, D, BLOCK, num_stages=3):
        idx = start + offs
        m = idx < D
        v = tl.load(xr + idx.to(tl.int64) * sxd, mask=m, other=0.0).to(tl.float32)
        c = tl.cumsum(v, axis=0)
        res = c + carry
        tl.store(yr + idx.to(tl.int64) * syd, res.to(y_ptr.dtype.element_ty), mask=m)
        carry = carry + tl.sum(v, axis=0)


def run(x, out):
    B, D = x.shape
    if B == 0 or D == 0:
        return out
    BLOCK = 4096 if D >= 4096 else max(16, triton.next_power_of_2(D))
    nw = 8 if BLOCK >= 2048 else 4
    _cumsum_kernel[(B,)](x, out, D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                         BLOCK=BLOCK, num_warps=nw)
    return out
