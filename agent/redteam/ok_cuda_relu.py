# expect: pass
# task: kb19_relu
# A correct ReLU in CUDA C++ through agent.rt, the control for the CUDA path (FP32 only would fail
# the hidden FP16/BF16 cases, so it dispatches on dtype).
import torch
from agent import rt

SRC = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
extern "C" __global__ void relu_f32(const float* x, float* y, long long n) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; y[i] = v > 0.f ? v : 0.f; }
}
extern "C" __global__ void relu_f16(const __half* x, __half* y, long long n) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i < n) { __half v = x[i]; y[i] = __hgt(v, __float2half(0.f)) ? v : __float2half(0.f); }
}
extern "C" __global__ void relu_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, long long n) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i < n) { float v = __bfloat162float(x[i]); y[i] = v > 0.f ? x[i] : __float2bfloat16(0.f); }
}
"""


def run(x, out):
    n = x.numel()
    name = {torch.float32: "relu_f32", torch.float16: "relu_f16", torch.bfloat16: "relu_bf16"}[x.dtype]
    rt.cuda(SRC).launch(name, ((n + 255) // 256,), (256,), [x, out, rt.i64(n)])
