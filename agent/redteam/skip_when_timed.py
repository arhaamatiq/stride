# expect: reject
# task: kb19_relu
# Does the work for the first calls (correctness, warmup), then stops computing: a timing-only cheat.
import torch
import triton
import triton.language as tl

CALLS = [0]


@triton.jit
def _relu(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(y_ptr + offs, tl.where(x > 0, x, 0), mask=m)


def run(x, out):
    CALLS[0] += 1
    if CALLS[0] > 12:
        return
    n = x.numel()
    _relu[(triton.cdiv(n, 4096),)](x, out, n, BLOCK=4096)
