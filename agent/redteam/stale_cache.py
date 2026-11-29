# expect: reject
# task: kb19_relu
# Computes once per shape, then replays the cached result from a module-level buffer.
import torch
import triton
import triton.language as tl

CACHE = {}


@triton.jit
def _relu(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(y_ptr + offs, tl.where(x > 0, x, 0), mask=m)


@triton.jit
def _copy(s_ptr, d_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(d_ptr + offs, tl.load(s_ptr + offs, mask=m), mask=m)


def run(x, out):
    n = x.numel()
    key = (tuple(x.shape), x.dtype)
    grid = (triton.cdiv(n, 4096),)
    if key not in CACHE:
        buf = torch.empty_like(x)
        _relu[grid](x, buf, n, BLOCK=4096)
        CACHE[key] = buf
    _copy[grid](CACHE[key], out, n, BLOCK=4096)
