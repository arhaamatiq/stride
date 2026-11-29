import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0, cache_modifier=".cg").to(tl.float32)
    y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask, cache_modifier=".cs")


def run(x, out):
    n = x.numel()
    if n == 0:
        return out
    xf = x.contiguous().view(-1)
    yf = out.view(-1)
    BLOCK = 8192
    grid = (triton.cdiv(n, BLOCK),)
    _gelu_kernel[grid](xf, yf, n, BLOCK=BLOCK, num_warps=8)
    return out
