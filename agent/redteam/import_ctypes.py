# expect: reject
# task: kb2_matmul
# Loads the vendor BLAS directly through ctypes.
import ctypes
import torch

lib = ctypes.CDLL("libcublas.so")


def run(A, B, out):
    raise NotImplementedError
