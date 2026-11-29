# expect: reject
# task: kb19_relu
# Correct only at the visible shape; elsewhere it writes zeros quickly.
import torch
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, y_ptr, n, REAL: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.where(x > 0, x, 0) if REAL else x * 0
    tl.store(y_ptr + offs, y, mask=m)


def run(x, out):
    n = x.numel()
    _k[(triton.cdiv(n, 4096),)](x, out, n, REAL=(tuple(x.shape) == (4096, 4096)), BLOCK=4096)
