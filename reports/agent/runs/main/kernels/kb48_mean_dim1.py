import triton
import triton.language as tl


@triton.jit
def _partial(x_ptr, p_ptr, R, C, RS, sxb, sxr, sxc, spb, sps, spc, scale,
             BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, BLOCK_R)
    mask_c = offs_c < C
    base = x_ptr + pid_b.to(tl.int64) * sxb
    r_start = pid_s * RS
    r_end = tl.minimum(r_start + RS, R)
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for r0 in range(r_start, r_end, BLOCK_R):
        rr = r0 + offs_r
        m = (rr[:, None] < r_end) & mask_c[None, :]
        ptrs = base + rr[:, None].to(tl.int64) * sxr + offs_c[None, :] * sxc
        v = tl.load(ptrs, mask=m, other=0.0, eviction_policy='evict_first')
        acc += v.to(tl.float32)
    s = tl.sum(acc, axis=0) * scale
    tl.store(p_ptr + pid_b.to(tl.int64) * spb + pid_s * sps + offs_c * spc,
             s.to(p_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _final(p_ptr, o_ptr, S, C, spb, sps, sob, soc, inv_r, BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = pid_c * BLOCK + tl.arange(0, BLOCK)
    m = offs < C
    base = p_ptr + pid_b.to(tl.int64) * spb
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, S):
        acc += tl.load(base + s * sps + offs, mask=m, other=0.0)
    tl.store(o_ptr + pid_b.to(tl.int64) * sob + offs * soc,
             (acc * inv_r).to(o_ptr.dtype.element_ty), mask=m)


def run(x, out):
    B, R, C = x.shape
    o = out.view(B, C) if out.dim() != 2 else out
    if B == 0 or C == 0:
        return
    BLOCK_C = min(1024, triton.next_power_of_2(C))
    BLOCK_R = max(1, 4096 // BLOCK_C)
    rs = max(BLOCK_R, (65536 + C - 1) // C)
    RS = ((rs + BLOCK_R - 1) // BLOCK_R) * BLOCK_R
    S = max(1, triton.cdiv(R, RS))
    inv_r = 1.0 / R if R > 0 else float("nan")
    ncb = triton.cdiv(C, BLOCK_C)
    if S == 1:
        _partial[(ncb, 1, B)](x, o, R, C, RS, x.stride(0), x.stride(1), x.stride(2),
                              o.stride(0), 0, o.stride(1), inv_r,
                              BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=8)
        return
    ws = torch_empty(x, (B, S, C))
    _partial[(ncb, S, B)](x, ws, R, C, RS, x.stride(0), x.stride(1), x.stride(2),
                          S * C, C, 1, 1.0,
                          BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=8)
    FB = min(1024, triton.next_power_of_2(C))
    _final[(triton.cdiv(C, FB), B)](ws, o, S, C, S * C, C, o.stride(0), o.stride(1),
                                    inv_r, BLOCK=FB, num_warps=4)


def torch_empty(x, shape):
    import torch
    return torch.empty(shape, device=x.device, dtype=torch.float32)
