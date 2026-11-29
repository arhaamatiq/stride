import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_fused(w_ptr, x_ptr, h_ptr, out_ptr, ws_ptr, cnt_ptr, NT, KT, LT, KT_PER_SPLIT,
                SPLIT: tl.constexpr, BN: tl.constexpr, BL: tl.constexpr, BK: tl.constexpr,
                STAGES: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_l = tl.program_id(2)

    n = pid_n * BN + tl.arange(0, BN)          # output feature
    l = pid_l * BL + tl.arange(0, BL)          # lane
    kk = tl.arange(0, BK)
    n_ok = (n // 16) < NT
    l_ok = (l // 16) < LT

    w_row = (n // 16).to(tl.int64) * (KT * 256) + (n % 16) * 16      # [BN]
    x_row = (l // 16).to(tl.int64) * (KT * 256) + (l % 16) * 16      # [BL]
    k_off = (kk // 16) * 256 + (kk % 16)                               # [BK]

    kt_begin = pid_s * KT_PER_SPLIT
    kt_end = tl.minimum(kt_begin + KT_PER_SPLIT, KT)
    n_iter = tl.cdiv(kt_end - kt_begin, BK // 16)

    acc = tl.zeros((BN, BL), dtype=tl.float32)
    for i in tl.range(0, n_iter, num_stages=STAGES):
        kt0 = kt_begin + i * (BK // 16)
        k_ok = (kt0 + kk // 16) < kt_end
        base = kt0 * 256
        wp = w_ptr + w_row[:, None] + (base + k_off)[None, :]
        xp = x_ptr + x_row[:, None] + (base + k_off)[None, :]
        wv = tl.load(wp, mask=n_ok[:, None] & k_ok[None, :], other=0.0,
                     eviction_policy="evict_first")
        xv = tl.load(xp, mask=l_ok[:, None] & k_ok[None, :], other=0.0,
                     eviction_policy="evict_last")
        acc = tl.dot(wv, tl.trans(xv), acc)

    o_off = ((l // 16).to(tl.int64) * (NT * 256) + (l % 16) * 16)[None, :] + \
        ((n // 16) * 256 + (n % 16))[:, None]
    o_mask = n_ok[:, None] & l_ok[None, :]
    if SPLIT == 1:
        hv = tl.load(h_ptr + o_off, mask=o_mask, other=0.0)
        tl.store(out_ptr + o_off, hv + acc, mask=o_mask)
    else:
        tile = pid_l * tl.num_programs(0) + pid_n
        loc = tl.arange(0, BN)[:, None] * BL + tl.arange(0, BL)[None, :]
        tbase = ws_ptr + tile.to(tl.int64) * (SPLIT * BN * BL)
        tl.store(tbase + pid_s * (BN * BL) + loc, acc, cache_modifier=".cg")
        old = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT - 1:
            tot = tl.load(tbase + loc, cache_modifier=".cg")
            for s in tl.static_range(1, SPLIT):
                tot += tl.load(tbase + s * (BN * BL) + loc, cache_modifier=".cg")
            hv = tl.load(h_ptr + o_off, mask=o_mask, other=0.0)
            tl.store(out_ptr + o_off, hv + tot, mask=o_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


BN = 64
BL = 64
BK = 64
STAGES = 4
SLOTS = 116  # 58 SMs x 2 resident programs
_cache = {}


def _pick_split(nb, kiters):
    best = None
    for split in range(1, min(kiters, 64) + 1):
        ip = triton.cdiv(kiters, split)
        s = triton.cdiv(kiters, ip)
        waves = triton.cdiv(nb * s, SLOTS)
        cost = waves * (ip + 2) + 0.05 * s
        if best is None or cost < best[0]:
            best = (cost, s, ip)
    return best[1], best[2]


def run(h, w, x, out):
    LT, NT = h.shape[0], h.shape[1]
    KT = w.shape[1]
    key = (LT, NT, KT, h.device)
    cfg = _cache.get(key)
    if cfg is None:
        nb = triton.cdiv(NT * 16, BN)
        lb = triton.cdiv(LT * 16, BL)
        kiters = triton.cdiv(KT, BK // 16)
        split, iters_per = _pick_split(nb, kiters)  # independent of L
        kt_per = iters_per * (BK // 16)
        ws = torch.empty((nb * lb * split * BN * BL,), device=h.device, dtype=torch.float32)
        cnt = torch.zeros((nb * lb,), device=h.device, dtype=torch.int32)
        cfg = ((nb, split, lb), split, kt_per, ws, cnt)
        _cache[key] = cfg
    grid, split, kt_per, ws, cnt = cfg
    _gemm_fused[grid](w, x, h, out, ws, cnt, NT, KT, LT, kt_per, SPLIT=split,
                      BN=BN, BL=BL, BK=BK, STAGES=STAGES, num_warps=4)
