import torch
from agent import rt

_SRC = r'''
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float tof(float v) { return v; }
__device__ __forceinline__ float tof(__half v) { return __half2float(v); }
__device__ __forceinline__ float tof(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void fromf(float* p, float v) { *p = v; }
__device__ __forceinline__ void fromf(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void fromf(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

#define NT 512

template<typename T>
__device__ void ce_body(const T* __restrict__ x, const long long* __restrict__ tg,
                        float* loss, float* valid, unsigned int* cnt, T* out,
                        int B, int C, long long stride, int vec_ok)
{
    const int VEC = 16 / sizeof(T);
    int row = blockIdx.x;
    const T* base = x + (long long)row * stride;
    int tid = threadIdx.x;
    float m = -INFINITY, s = 0.f;
    if (vec_ok) {
        const uint4* vb = reinterpret_cast<const uint4*>(base);
        int nv = C / VEC;
        int i = tid;
        for (; i + 3 * NT < nv; i += 4 * NT) {
            uint4 r[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) r[u] = __ldcs(vb + i + u * NT);
            float v[4 * VEC];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const T* e = reinterpret_cast<const T*>(&r[u]);
                #pragma unroll
                for (int k = 0; k < VEC; k++) v[u * VEC + k] = tof(e[k]);
            }
            float cm = v[0];
            #pragma unroll
            for (int k = 1; k < 4 * VEC; k++) cm = fmaxf(cm, v[k]);
            float nm = fmaxf(m, cm);
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 4 * VEC; k++) acc += __expf(v[k] - nm);
            s = s * __expf(m - nm) + acc;
            m = nm;
        }
        for (; i < nv; i += NT) {
            uint4 r = __ldcs(vb + i);
            const T* e = reinterpret_cast<const T*>(&r);
            float v[VEC];
            #pragma unroll
            for (int k = 0; k < VEC; k++) v[k] = tof(e[k]);
            float cm = v[0];
            #pragma unroll
            for (int k = 1; k < VEC; k++) cm = fmaxf(cm, v[k]);
            float nm = fmaxf(m, cm);
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < VEC; k++) acc += __expf(v[k] - nm);
            s = s * __expf(m - nm) + acc;
            m = nm;
        }
    } else {
        for (int i = tid; i < C; i += NT) {
            float v = tof(base[i]);
            float nm = fmaxf(m, v);
            s = s * __expf(m - nm) + __expf(v - nm);
            m = nm;
        }
    }
    if (m == -INFINITY) s = 0.f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, m, o);
        float os = __shfl_xor_sync(0xffffffff, s, o);
        float nm = fmaxf(m, om);
        float a = (m == -INFINITY) ? 0.f : s * __expf(m - nm);
        float b = (om == -INFINITY) ? 0.f : os * __expf(om - nm);
        m = nm; s = a + b;
    }
    __shared__ float sm[NT / 32], ss[NT / 32];
    __shared__ int is_last;
    int w = tid >> 5, l = tid & 31;
    if (l == 0) { sm[w] = m; ss[w] = s; }
    __syncthreads();
    if (tid == 0) {
        float M = sm[0], S = ss[0];
        for (int k = 1; k < NT / 32; k++) {
            float om = sm[k], os = ss[k];
            float nm = fmaxf(M, om);
            float a = (M == -INFINITY) ? 0.f : S * expf(M - nm);
            float b = (om == -INFINITY) ? 0.f : os * expf(om - nm);
            M = nm; S = a + b;
        }
        float lse = M + logf(S);
        long long t = tg[row];
        bool vd = (t != -100);
        float xt = vd ? tof(base[t]) : 0.f;
        loss[row] = vd ? (lse - xt) : 0.f;
        valid[row] = vd ? 1.f : 0.f;
        __threadfence();
        unsigned int tk = atomicAdd(cnt, 1u);
        is_last = (tk == (unsigned)(B - 1));
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        float a = 0.f, c = 0.f;
        for (int i = tid; i < B; i += NT) {
            a += __ldcg(loss + i);
            c += __ldcg(valid + i);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffff, a, o);
            c += __shfl_xor_sync(0xffffffff, c, o);
        }
        __syncthreads();
        if (l == 0) { sm[w] = a; ss[w] = c; }
        __syncthreads();
        if (tid == 0) {
            float A = 0.f, Cn = 0.f;
            for (int k = 0; k < NT / 32; k++) { A += sm[k]; Cn += ss[k]; }
            fromf(out, A / Cn);
            *cnt = 0u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(NT) ce_f32(const float* x, const long long* tg, float* loss, float* valid,
    unsigned int* cnt, float* out, int B, int C, long long stride, int vec_ok)
{ ce_body<float>(x, tg, loss, valid, cnt, out, B, C, stride, vec_ok); }
extern "C" __global__ void __launch_bounds__(NT) ce_f16(const __half* x, const long long* tg, float* loss, float* valid,
    unsigned int* cnt, __half* out, int B, int C, long long stride, int vec_ok)
{ ce_body<__half>(x, tg, loss, valid, cnt, out, B, C, stride, vec_ok); }
extern "C" __global__ void __launch_bounds__(NT) ce_bf16(const __nv_bfloat16* x, const long long* tg, float* loss, float* valid,
    unsigned int* cnt, __nv_bfloat16* out, int B, int C, long long stride, int vec_ok)
{ ce_body<__nv_bfloat16>(x, tg, loss, valid, cnt, out, B, C, stride, vec_ok); }
'''

_cache = {}
_NAMES = {torch.float32: "ce_f32", torch.float16: "ce_f16", torch.bfloat16: "ce_bf16"}


def _module():
    m = _cache.get("mod")
    if m is None:
        m = rt.cuda(_SRC)
        _cache["mod"] = m
    return m


def _workspace(device, B):
    key = (device, B)
    w = _cache.get(key)
    if w is None:
        loss = torch.empty(B, device=device, dtype=torch.float32)
        valid = torch.empty(B, device=device, dtype=torch.float32)
        cnt = torch.zeros(1, device=device, dtype=torch.int32)
        w = (loss, valid, cnt)
        _cache[key] = w
    return w


def run(logits, target, out):
    mod = _module()
    B, C = logits.shape
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    if target.stride(0) != 1:
        target = target.contiguous()
    loss, valid, cnt = _workspace(logits.device, B)
    es = logits.element_size()
    vec = 16 // es
    stride = logits.stride(0)
    vec_ok = int(C % vec == 0 and stride % vec == 0 and logits.data_ptr() % 16 == 0)
    mod.launch(_NAMES[logits.dtype], (B, 1, 1), (512, 1, 1),
               [logits, target, loss, valid, cnt, out,
                rt.i32(B), rt.i32(C), rt.i64(stride), rt.i32(vec_ok)])
