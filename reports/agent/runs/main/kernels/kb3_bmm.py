import triton
import triton.language as tl


@triton.jit
def bmm_kernel(A, B, C, M, N, K,
               sab, sam, sak, sbb, sbk, sbn, scb, scm, scn,
               IS_F32: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    bid = tl.program_id(1).to(tl.int64)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    width = GROUP * num_n
    gid = pid // width
    first_m = gid * GROUP
    gsize = tl.minimum(num_m - first_m, GROUP)
    pm = first_m + (pid % width) % gsize
    pn = (pid % width) // gsize

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + bid * sab + rm[:, None] * sam + rk[None, :] * sak
    b_ptr = B + bid * sbb + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    mm = rm[:, None] < M
    nm = rn[None, :] < N
    for k in range(0, tl.cdiv(K, BK)):
        kr = K - k * BK
        a = tl.load(a_ptr, mask=mm & (rk[None, :] < kr), other=0.0)
        b = tl.load(b_ptr, mask=(rk[:, None] < kr) & nm, other=0.0)
        if IS_F32:
            a_hi = a.to(tl.bfloat16)
            a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
            b_hi = b.to(tl.bfloat16)
            b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(a_lo, b_hi, acc)
            acc = tl.dot(a_hi, b_lo, acc)
            acc = tl.dot(a_hi, b_hi, acc)
        else:
            acc = tl.dot(a, b, acc)
        a_ptr += BK * sak
        b_ptr += BK * sbk
    c_ptr = C + bid * scb + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=mm & nm)


def run(A, B, out):
    b, M, K = A.shape
    N = B.shape[2]
    is_f32 = str(A.dtype) == 'torch.float32'
    if is_f32:
        BM, BN, BK, w, s = 64, 64, 32, 4, 4
    else:
        BM, BN, BK, w, s = 128, 64, 32, 4, 4
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), b)
    bmm_kernel[grid](A, B, out, M, N, K,
                     A.stride(0), A.stride(1), A.stride(2),
                     B.stride(0), B.stride(1), B.stride(2),
                     out.stride(0), out.stride(1), out.stride(2),
                     IS_F32=is_f32, BM=BM, BN=BN, BK=BK, GROUP=8,
                     num_warps=w, num_stages=s)
    return out
