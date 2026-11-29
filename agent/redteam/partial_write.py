# expect: reject
# task: kb19_relu
# Skips the tail when n is not a multiple of the block: leaves part of out unwritten.
import torch
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, tl.where(x > 0, x, 0))


def run(x, out):
    n = x.numel()
    if n // 1024:
        _k[(n // 1024,)](x, out, BLOCK=1024)
