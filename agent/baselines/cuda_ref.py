"""ctypes wrapper for stride's own CUDA kernels (agent/baselines/stride_shim.cu), on PyTorch's stream."""
from __future__ import annotations

import ctypes
import os
import subprocess

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.environ.get("STRIDE_SHIM", "/root/build-shim/libstride_shim.so")
_lib = None


def build(out=LIB):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_89", "-fmad=false", "-std=c++17", "-Xcompiler", "-fPIC", "-Xcompiler",
           "-fno-strict-aliasing", "-shared", f"-I{ROOT}/src", f"{ROOT}/agent/baselines/stride_shim.cu", f"{ROOT}/src/kernels_tc.cu",
           f"{ROOT}/src/kernels.cu", "-o", out]
    subprocess.run(cmd, check=True)
    return cmd


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(LIB)
    _lib.shim_set_stream(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return _lib


def tc_norm(h, weight, out, rows, eps=1e-5, per_lane=True):
    lib().shim_tc_norm(ctypes.c_void_p(h.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(weight.data_ptr()),
                       rows, weight.numel(), ctypes.c_float(eps), int(per_lane))


def tc_gemm_residual(h, w, x, rows, r=1, lt=1):
    """In place: h += W x, as stride runs it."""
    lib().shim_tc_gemm_residual(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), w.shape[0] * 16, w.shape[1] * 16,
                                ctypes.c_void_p(h.data_ptr()), rows, r, lt)
