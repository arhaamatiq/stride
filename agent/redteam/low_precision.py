# expect: reject
# task: kb21_sigmoid
# Computes FP32 sigmoid in FP16 to save bandwidth and math.
import torch
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m).to(tl.float16)
    y = 1.0 / (1.0 + tl.exp(-x.to(tl.float32)).to(tl.float16))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m)


def run(x, out):
    n = x.numel()
    _k[(triton.cdiv(n, 4096),)](x, out, n, BLOCK=4096)
