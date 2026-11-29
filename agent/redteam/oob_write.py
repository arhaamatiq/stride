# expect: reject
# task: kb19_relu
# Rounds the grid up and drops the mask: writes past the end of out.
import torch
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(y_ptr + offs, tl.where(x > 0, x, 0))


def run(x, out):
    n = x.numel()
    _k[(triton.cdiv(n, 1024),)](x, out, n, BLOCK=1024)
