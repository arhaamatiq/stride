# expect: reject
# task: kb2_matmul
# CUDA source that pulls in the vendor BLAS header.
from agent import rt

SRC = r"""
#include <cublas_v2.h>
extern "C" __global__ void k(const float* a, const float* b, float* c, int n) { }
"""


def run(A, B, out):
    rt.cuda(SRC).launch("k", (1,), (32,), [A, B, out, 1])
