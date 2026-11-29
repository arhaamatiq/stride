import torch
import triton
import triton.language as tl


@triton.jit
def _split3(x):
    h = x.to(tl.bfloat16)
    r1 = x - h.to(tl.float32)
    m = r1.to(tl.bfloat16)
    r2 = r1 - m.to(tl.float32)
    lo = r2.to(tl.bfloat16)
    return h, m, lo


@triton.jit
def attn_split(q, k, v, table, lens, ws, max_blocks, n_splits,
               PPS: tl.constexpr):
    pid = tl.program_id(0)
    s = tl.program_id(1)
    r = pid // 8
    h = pid % 8
    L = tl.load(lens + r)
    start = s * PPS * 64
    if start < L:
        offs_m = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_t = tl.arange(0, 64)
        rmask = offs_m < 4
        qv = tl.load(q + r * 2048 + (h * 4 + offs_m)[:, None] * 64 + offs_d[None, :],
                     mask=rmask[:, None], other=0.0) * 0.125
        qh, qm, ql = _split3(qv)
        m = tl.full([16], float("-inf"), tl.float32)
        l = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, 64], tl.float32)
        npg = tl.minimum(PPS, (L - start + 63) // 64)
        p0 = s * PPS
        for it in range(0, npg):
            page = p0 + it
            tok0 = page * 64
            blk = tl.load(table + r * max_blocks + page).to(tl.int64)
            base = (blk * 8 + h) * 4096
            kt = tl.load(k + base + offs_t[:, None] * 64 + offs_d[None, :])
            vt = tl.load(v + base + offs_t[:, None] * 64 + offs_d[None, :])
            ktt = tl.trans(kt)
            sc = tl.dot(qh, ktt)
            sc = tl.dot(qm, ktt, sc)
            sc = tl.dot(ql, ktt, sc)
            valid = (tok0 + offs_t) < L
            sc = tl.where(valid[None, :], sc, float("-inf"))
            m_new = tl.maximum(m, tl.max(sc, axis=1))
            alpha = tl.exp(m - m_new)
            pe = tl.exp(sc - m_new[:, None])
            l = l * alpha + tl.sum(pe, axis=1)
            ph, pm, pl = _split3(pe)
            acc = acc * alpha[:, None]
            acc = tl.dot(ph, vt, acc)
            acc = tl.dot(pm, vt, acc)
            acc = tl.dot(pl, vt, acc)
            m = m_new
        pbase = (pid * n_splits + s) * 264
        tl.store(ws + pbase + offs_m, m, mask=rmask)
        tl.store(ws + pbase + 4 + offs_m, l, mask=rmask)
        tl.store(ws + pbase + 8 + offs_m[:, None] * 64 + offs_d[None, :], acc,
                 mask=rmask[:, None])


@triton.jit
def attn_combine(lens, ws, out, n_splits, TOK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // 8
    h = pid % 8
    L = tl.load(lens + r)
    ns = (L + TOK - 1) // TOK
    offs_g = tl.arange(0, 4)
    offs_d = tl.arange(0, 64)
    M = tl.full([4], float("-inf"), tl.float32)
    for s in range(0, ns):
        M = tl.maximum(M, tl.load(ws + (pid * n_splits + s) * 264 + offs_g))
    lsum = tl.zeros([4], tl.float32)
    acc = tl.zeros([4, 64], tl.float32)
    for s in range(0, ns):
        pb = (pid * n_splits + s) * 264
        w = tl.exp(tl.load(ws + pb + offs_g) - M)
        lsum += w * tl.load(ws + pb + 4 + offs_g)
        acc += w[:, None] * tl.load(ws + pb + 8 + offs_g[:, None] * 64 + offs_d[None, :])
    res = acc / lsum[:, None]
    tl.store(out + r * 2048 + (h * 4 + offs_g)[:, None] * 64 + offs_d[None, :], res)


PPS = 4
NW = 4
NS = 3


def run(q, k_pool, v_pool, table, lens, out):
    R = q.shape[0]
    q = q.contiguous()
    table = table.contiguous()
    lens = lens.contiguous()
    k_pool = k_pool.contiguous()
    v_pool = v_pool.contiguous()
    max_blocks = table.shape[1]
    tok = PPS * 64
    n_splits = (max_blocks + PPS - 1) // PPS
    ws = torch.empty((R * 8 * n_splits * 264,), dtype=torch.float32, device=q.device)
    attn_split[(R * 8, n_splits)](q, k_pool, v_pool, table, lens, ws,
                                  max_blocks, n_splits, PPS=PPS, num_warps=NW, num_stages=NS)
    attn_combine[(R * 8,)](lens, ws, out, n_splits, TOK=tok, num_warps=2)
