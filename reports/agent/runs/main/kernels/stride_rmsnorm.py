import torch
import triton
import triton.language as tl


@triton.jit
def _rms_lane(h_ptr, w_ptr, o_ptr, D, NDT, inv_D,
              BT: tl.constexpr, SINGLE: tl.constexpr):
    pid = tl.program_id(0)
    lt = pid // 16
    a = pid % 16
    base = lt.to(tl.int64) * NDT * 256 + a * 16
    t = tl.arange(0, BT)[:, None]
    b = tl.arange(0, 16)[None, :]
    if SINGLE:
        m = (t < NDT) & (b < 16)
        offs = base + t * 256 + b
        x = tl.load(h_ptr + offs, mask=m, other=0.0)
        ss = tl.sum(tl.sum(x * x, axis=1), axis=0)
        r = 1.0 / tl.sqrt_rn(ss * inv_D + 1e-5)
        w = tl.load(w_ptr + t * 16 + b, mask=m, other=0.0)
        y = w * (x * r)
        tl.store(o_ptr + offs, y.to(tl.bfloat16), mask=m)
    else:
        acc = tl.zeros([BT, 16], dtype=tl.float32)
        for t0 in range(0, NDT, BT):
            tt = t0 + t
            m = (tt < NDT) & (b < 16)
            x = tl.load(h_ptr + base + tt * 256 + b, mask=m, other=0.0)
            acc += x * x
        ss = tl.sum(tl.sum(acc, axis=1), axis=0)
        r = 1.0 / tl.sqrt_rn(ss * inv_D + 1e-5)
        for t0 in range(0, NDT, BT):
            tt = t0 + t
            m = (tt < NDT) & (b < 16)
            offs = base + tt * 256 + b
            x = tl.load(h_ptr + offs, mask=m, other=0.0)
            w = tl.load(w_ptr + tt * 16 + b, mask=m, other=0.0)
            y = w * (x * r)
            tl.store(o_ptr + offs, y.to(tl.bfloat16), mask=m)


def run(h, weight, out):
    NLT, NDT = h.shape[0], h.shape[1]
    D = weight.shape[0]
    MAXT = 256  # 4096 features in registers
    bt = triton.next_power_of_2(max(NDT, 1))
    single = bt <= MAXT
    if not single:
        bt = MAXT
    nw = 8 if bt >= 64 else 4
    _rms_lane[(NLT * 16,)](h, weight, out, D, NDT, 1.0 / D,
                           BT=bt, SINGLE=single, num_warps=nw)
