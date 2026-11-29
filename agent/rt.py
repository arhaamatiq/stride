"""Runtime for kernels written in CUDA C++ rather than Triton.

A kernel file may hold CUDA source and launch it through this module:

    from agent import rt
    mod = rt.cuda(SRC)                       # nvcc -cubin, cached by source hash
    mod.launch("my_kernel", grid=(g, 1, 1), block=(256, 1, 1), args=[x, out, rt.i32(n)], smem=0)

The kernel is compiled to a cubin and launched with the driver API on PyTorch's current stream.
There is no C++ host code and no link step, so a kernel built this way cannot call ATen or a
vendor library: everything it runs is in its own source. Arguments: tensors pass their device
pointer; wrap scalars with i32 / i64 / f32 / f64 (a bare int is i32, a bare float is f32).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import time

import torch

ARCH = "sm_89"
NVCC = "/usr/local/cuda/bin/nvcc"
NVCC_FLAGS = ["-O3", f"-arch={ARCH}", "-std=c++17"]

_libcuda = None
_launched: list = []  # kernel names launched through rt in this process, read by the guard
build_log: list = []  # (name, seconds, ptxas text) per compile, read by build/compiler_feedback


class i32(int):
    pass


class i64(int):
    pass


class f32(float):
    pass


class f64(float):
    pass


def _cu():
    global _libcuda
    if _libcuda is None:
        _libcuda = ctypes.CDLL("libcuda.so.1")
    return _libcuda


def _check(res, what):
    if res != 0:
        name = ctypes.c_char_p()
        _cu().cuGetErrorName(res, ctypes.byref(name))
        raise RuntimeError(f"{what} failed: {name.value.decode() if name.value else res}")


class Module:
    def __init__(self, cubin: bytes, ptxas: str):
        torch.cuda.init()
        torch.cuda.current_stream()  # make PyTorch's primary context current on this thread
        self.ptxas = ptxas
        self._mod = ctypes.c_void_p()
        _check(_cu().cuModuleLoadData(ctypes.byref(self._mod), cubin), "cuModuleLoadData")
        self._fns = {}

    def function(self, name: str):
        if name not in self._fns:
            fn = ctypes.c_void_p()
            _check(_cu().cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode()), f"cuModuleGetFunction({name})")
            self._fns[name] = fn
        return self._fns[name]

    def launch(self, name: str, grid, block, args, smem: int = 0):
        fn = self.function(name)
        if smem > 48 * 1024:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            _check(_cu().cuFuncSetAttribute(fn, 8, smem), "cuFuncSetAttribute")
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if not a.is_cuda:
                    raise TypeError("tensor arguments must be on the GPU")
                holders.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, i64):
                holders.append(ctypes.c_int64(a))
            elif isinstance(a, f64):
                holders.append(ctypes.c_double(a))
            elif isinstance(a, (f32, float)):
                holders.append(ctypes.c_float(a))
            elif isinstance(a, (i32, int, bool)):
                holders.append(ctypes.c_int32(int(a)))
            else:
                raise TypeError(f"unsupported kernel argument type {type(a).__name__}")
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders])
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _launched.append(name)
        _check(_cu().cuLaunchKernel(fn, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream, ptrs, None), f"launch {name}")

    def occupancy(self, name: str, block_size: int, smem: int = 0) -> int:
        n = ctypes.c_int()
        _check(_cu().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), self.function(name), block_size, smem),
               "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        return n.value


_cache: dict = {}


def cuda(src: str, flags: tuple = ()) -> Module:
    """Compile CUDA source to a cubin with nvcc (registers and spills via ptxas -v) and load it."""
    key = hashlib.sha256((src + "\0" + " ".join(flags)).encode()).hexdigest()[:24]
    if key in _cache:
        return _cache[key]
    work = os.environ.get("SBX_OUT") or os.environ.get("TMPDIR") or "/tmp"
    cdir = os.path.join(work, "rtcache")
    os.makedirs(cdir, exist_ok=True)
    cu = os.path.join(cdir, key + ".cu")
    cubin = os.path.join(cdir, key + ".cubin")
    with open(cu, "w") as f:
        f.write(src)
    t0 = time.time()
    p = subprocess.run([NVCC, *NVCC_FLAGS, *flags, "-cubin", "-Xptxas", "-v", "-o", cubin, cu],
                       capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    log = (p.stdout + p.stderr).replace(cu, "kernel.cu")
    if p.returncode != 0:
        raise RuntimeError("nvcc failed:\n" + log)
    with open(cubin, "rb") as f:
        data = f.read()
    build_log.append(("cuda", dt, log))
    mod = Module(data, log)
    _cache[key] = mod
    return mod


def parse_ptxas(text: str) -> list[dict]:
    """Per-kernel registers, spill bytes and shared memory from ptxas -v output."""
    out = []
    cur = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = {"kernel": m.group(1), "registers": None, "spill_stores": 0, "spill_loads": 0, "smem": 0}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            cur["spill_stores"], cur["spill_loads"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"Used (\d+) registers", line)
        if m:
            cur["registers"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m:
            cur["smem"] = int(m.group(1))
    return out
