import triton
import triton.language as tl

K = 4
S = 1
P = 1


@triton.jit
def _maxpool_kernel(x_ptr, o_ptr, H, W, HO, WO,
                    sxn, sxc, sxh, sxw, C,
                    BH: tl.constexpr, BW: tl.constexpr, KS: tl.constexpr, PAD: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_nc = tl.program_id(2)
    n = pid_nc // C
    c = pid_nc % C
    oh = pid_h * BH + tl.arange(0, BH)[:, None]
    ow = pid_w * BW + tl.arange(0, BW)[None, :]
    base = x_ptr + n.to(tl.int64) * sxn + c.to(tl.int64) * sxc
    acc = tl.full((BH, BW), float("-inf"), tl.float32)
    for i in tl.static_range(KS):
        ih = oh - PAD + i
        mh = (ih >= 0) & (ih < H)
        for j in tl.static_range(KS):
            iw = ow - PAD + j
            m = mh & (iw >= 0) & (iw < W)
            v = tl.load(base + ih * sxh + iw * sxw, mask=m, other=float("-inf"))
            acc = tl.maximum(acc, v.to(tl.float32))
    om = (oh < HO) & (ow < WO)
    obase = o_ptr + pid_nc.to(tl.int64) * HO * WO
    tl.store(obase + oh * WO + ow, acc.to(o_ptr.dtype.element_ty), mask=om)


def run(x, out):
    N, C, H, W = x.shape
    HO = (H + 2 * P - K) // S + 1
    WO = (W + 2 * P - K) // S + 1
    BW = min(256, triton.next_power_of_2(WO))
    BH = max(1, 4096 // BW)
    grid = (triton.cdiv(WO, BW), triton.cdiv(HO, BH), N * C)
    _maxpool_kernel[grid](x, out, H, W, HO, WO,
                          x.stride(0), x.stride(1), x.stride(2), x.stride(3), C,
                          BH=BH, BW=BW, KS=K, PAD=P, num_warps=8)
    return out
