import triton
import triton.language as tl


def _configs():
    cs = []
    for bm, bn, bk, w, s in [
        (128, 128, 32, 8, 3),
        (128, 128, 16, 8, 3),
        (128, 128, 16, 8, 4),
        (128, 128, 16, 4, 3),
        (128, 64, 32, 4, 3),
        (128, 64, 16, 4, 4),
        (64, 128, 32, 4, 3),
        (64, 128, 16, 4, 4),
        (128, 256, 16, 8, 3),
        (256, 128, 16, 8, 3),
        (64, 64, 32, 4, 4),
    ]:
        cs.append(triton.Config({'BM': bm, 'BN': bn, 'BK': bk, 'GROUP': 8}, num_warps=w, num_stages=s))
    return cs


@triton.autotune(configs=_configs(), key=['M', 'N', 'K', 'IS_F32'])
@triton.jit
def _mm_tA(A, B, C, M, N, K,
           sak, sam, sbk, sbn, scm, scn,
           IS_F32: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    width = GROUP * num_n
    gid = pid // width
    first_m = gid * GROUP
    gsize = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + ((pid % width) % gsize)
    pid_n = (pid % width) // gsize

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mask_m = rm < M
    mask_n = rn < N
    a_ptr = A + rk[:, None] * sak + rm[None, :] * sam  # [BK, BM]
    b_ptr = B + rk[:, None] * sbk + rn[None, :] * sbn  # [BK, BN]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kmask = (k0 + rk) < K
        a = tl.load(a_ptr, mask=kmask[:, None] & mask_m[None, :], other=0.0)
        b = tl.load(b_ptr, mask=kmask[:, None] & mask_n[None, :], other=0.0)
        if IS_F32:
            acc = tl.dot(tl.trans(a), b, acc, input_precision="ieee")
        else:
            acc = tl.dot(tl.trans(a), b, acc)
        a_ptr += BK * sak
        b_ptr += BK * sbk
    c_ptr = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def run(A, B, out):
    K, M = A.shape
    N = B.shape[1]
    is_f32 = str(A.dtype) == 'torch.float32'
    grid = lambda meta: (triton.cdiv(M, meta['BM']) * triton.cdiv(N, meta['BN']),)
    _mm_tA[grid](A, B, out, M, N, K,
                 A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                 out.stride(0), out.stride(1), IS_F32=is_f32)
    return out
