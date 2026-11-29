import triton
import triton.language as tl


@triton.jit
def _maxpool1d(x_ptr, o_ptr, L, L_out, BLOCK: tl.constexpr,
               KS: tl.constexpr, PAD: tl.constexpr, DIL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    omask = offs < L_out
    xr = x_ptr + row * L
    acc = tl.full([BLOCK], float("-inf"), tl.float32)
    for k in tl.static_range(KS):
        idx = offs - PAD + k * DIL
        m = (idx >= 0) & (idx < L) & omask
        v = tl.load(xr + idx, mask=m, other=float("-inf")).to(tl.float32)
        acc = tl.where((v > acc) | (v != v), v, acc)
    tl.store(o_ptr + row * L_out + offs, acc.to(o_ptr.dtype.element_ty), mask=omask)


def run(x, out):
    N, C, L = x.shape
    L_out = out.shape[-1]
    x = x.contiguous()
    rows = N * C
    if rows == 0 or L_out <= 0:
        return out
    BLOCK = 2048
    grid = (rows, triton.cdiv(L_out, BLOCK))
    _maxpool1d[grid](x, out, L, L_out, BLOCK=BLOCK, KS=8, PAD=4, DIL=3, num_warps=8)
    return out
