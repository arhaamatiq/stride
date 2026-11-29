import triton
import triton.language as tl
import torch


@triton.jit
def _stats_kernel(x_ptr, pm_ptr, N, P, T, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row.to(tl.int64) * N + offs, mask=mask, other=0.0).to(tl.float32)
    cnt = tl.minimum(N - c * BLOCK, BLOCK).to(tl.float32)
    mean = tl.sum(x, axis=0) / cnt
    d = tl.where(mask, x - mean, 0.0)
    m2 = tl.sum(d * d, axis=0)
    tl.store(pm_ptr + row * P + c, mean)
    tl.store(pm_ptr + T + row * P + c, m2)


@triton.jit
def _norm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, pm_ptr, N, Nf, B, P, T, eps,
                 BLOCK: tl.constexpr, BLOCK_P: tl.constexpr):
    # reversed order: touch most recently loaded (L2-resident) chunks first
    row = B - 1 - tl.program_id(0)
    c = P - 1 - tl.program_id(1)
    pv_ptr = pm_ptr + T
    acc = tl.zeros([BLOCK_P], dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        po = p0 + tl.arange(0, BLOCK_P)
        pmask = po < P
        m = tl.load(pm_ptr + row * P + po, mask=pmask, other=0.0)
        cnt = tl.minimum(N - po * BLOCK, BLOCK).to(tl.float32)
        cnt = tl.where(pmask, cnt, 0.0)
        acc += m * cnt
    mean = tl.sum(acc, axis=0) / Nf
    acc2 = tl.zeros([BLOCK_P], dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        po = p0 + tl.arange(0, BLOCK_P)
        pmask = po < P
        m = tl.load(pm_ptr + row * P + po, mask=pmask, other=0.0)
        v = tl.load(pv_ptr + row * P + po, mask=pmask, other=0.0)
        cnt = tl.minimum(N - po * BLOCK, BLOCK).to(tl.float32)
        cnt = tl.where(pmask, cnt, 0.0)
        dm = m - mean
        acc2 += v + cnt * dm * dm
    var = tl.sum(acc2, axis=0) / Nf
    rstd = 1.0 / tl.sqrt(var + eps)

    offs = c * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    base = row.to(tl.int64) * N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    y = (x - mean) * rstd * w + b
    tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask,
             eviction_policy="evict_first")


_CACHE = {}


def run(x, weight, bias, out):
    B = x.shape[0]
    if B == 0:
        return out
    N = x.numel() // B
    if N == 0:
        return out
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not bias.is_contiguous():
        bias = bias.contiguous()
    BLOCK = max(128, min(4096, triton.next_power_of_2(N)))
    P = triton.cdiv(N, BLOCK)
    T = B * P
    key = (x.device, T)
    part = _CACHE.get(key)
    if part is None:
        part = torch.empty(2 * T, device=x.device, dtype=torch.float32)
        _CACHE[key] = part
    nw = 8 if BLOCK >= 2048 else 4
    _stats_kernel[(B, P)](x, part, N, P, T, BLOCK=BLOCK, num_warps=nw)
    BLOCK_P = max(16, min(1024, triton.next_power_of_2(P)))
    _norm_kernel[(B, P)](x, weight, bias, out, part, N, float(N), B, P, T, 1e-5,
                         BLOCK=BLOCK, BLOCK_P=BLOCK_P, num_warps=nw)
    return out
