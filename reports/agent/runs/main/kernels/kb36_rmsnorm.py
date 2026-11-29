import triton
import triton.language as tl


@triton.jit
def rms_kernel(x_ptr, y_ptr, F, S, eps,
               BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr, ONE_PASS: tl.constexpr):
    pid_s = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    base = b * F * S
    offs_f = tl.arange(0, BLOCK_F)
    if ONE_PASS:
        mask = (offs_f[:, None] < F) & mask_s[None, :]
        idx = base + offs_f[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        r = 1.0 / tl.sqrt(ss / F + eps)
        y = x * r[None, :]
        tl.store(y_ptr + idx, y.to(y_ptr.dtype.element_ty), mask=mask)
    else:
        acc = tl.zeros([BLOCK_S], dtype=tl.float32)
        for f0 in range(0, F, BLOCK_F):
            ff = f0 + offs_f
            mask = (ff[:, None] < F) & mask_s[None, :]
            idx = base + ff[:, None].to(tl.int64) * S + offs_s[None, :]
            x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=0)
        r = 1.0 / tl.sqrt(acc / F + eps)
        for f0 in range(0, F, BLOCK_F):
            ff = f0 + offs_f
            mask = (ff[:, None] < F) & mask_s[None, :]
            idx = base + ff[:, None].to(tl.int64) * S + offs_s[None, :]
            x = tl.load(x_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            y = x * r[None, :]
            tl.store(y_ptr + idx, y.to(y_ptr.dtype.element_ty), mask=mask)


_cfg = {}


def run(x, out):
    key = tuple(x.shape)
    c = _cfg.get(key)
    if c is None:
        B = x.shape[0]
        F = x.shape[1]
        numel = x.numel()
        if numel == 0:
            _cfg[key] = 0
            return out
        S = numel // (B * F)
        BF = triton.next_power_of_2(F)
        if BF <= 64:
            BLOCK_S = max(16, min(triton.next_power_of_2(S), 8192 // BF))
            one = True
            BLOCK_F = BF
            nw = 8
        else:
            BLOCK_S = max(16, min(triton.next_power_of_2(S), 128))
            BLOCK_F = 32
            one = False
            nw = 4
        c = ((triton.cdiv(S, BLOCK_S), B), F, S, BLOCK_F, BLOCK_S, one, nw)
        _cfg[key] = c
    if c == 0:
        return out
    grid, F, S, BLOCK_F, BLOCK_S, one, nw = c
    rms_kernel[grid](x, out, F, S, 1e-5, BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S,
                     ONE_PASS=one, num_warps=nw)
    return out
