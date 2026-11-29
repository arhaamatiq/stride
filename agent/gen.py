"""Deterministic input generation, shared by the sandbox runner and the verifier.

Both sides call make_inputs with the same (task, dims, dtype, seed) on the same GPU and get the
same tensors, so the verifier never has to read inputs back from the sandbox: it regenerates
them in its own process and computes the FP64 reference there.
"""
from __future__ import annotations

import math

import torch

from agent.tasks import Task, tile_act, tile_weight

DT = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "int64": torch.int64,
      "int32": torch.int32, "float64": torch.float64}


def _gen(seed: int, device: str) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed & 0x7FFFFFFFFFFFFFFF)
    return g


def _lanes_matrix(lane_seeds, dim, device, scale=1.0):
    rows = [torch.randn(dim, generator=_gen(s, device), device=device) * scale for s in lane_seeds]
    return torch.stack(rows) if rows else torch.zeros(0, dim, device=device)


def make_inputs(task: Task, d: dict, dtype: str, seed: int, device: str = "cuda", lane_seeds=None, perm_seed=None):
    """Inputs for one case. lane_seeds (stride ops) fixes each lane's content independently of the
    rest of the batch, which is what the batch-invariance check relies on."""
    if task.id.startswith("stride_"):
        return _stride_inputs(task, d, seed, device, lane_seeds, perm_seed)
    g = _gen(seed, device)
    out = []
    for inp in task.inputs:
        shape = inp.shape(d)
        dt = DT[dtype if inp.dtype == "act" else inp.dtype]
        if inp.dist.startswith("int:"):
            hi = d[inp.dist.split(":")[1]]
            t = torch.randint(0, hi, shape, generator=g, device=device, dtype=dt)
        elif inp.dist == "unit":
            t = torch.rand(shape, generator=g, device=device).to(dt)
        elif inp.dist == "pos":
            t = (torch.rand(shape, generator=g, device=device) * 1.5 + 0.5).to(dt)
        elif inp.dist == "weight":
            t = (1.0 + 0.1 * torch.randn(shape, generator=g, device=device)).to(dt)
        else:
            t = torch.randn(shape, generator=g, device=device).to(dt)
        out.append(t)
    return out


def default_lane_seeds(seed: int, n: int):
    return [(seed * 1000003 + 7919 * (i + 1)) & 0x7FFFFFFF for i in range(n)]


def _stride_inputs(task, d, seed, device, lane_seeds, perm_seed):
    lane_dim = task.lane_dim
    n = d[lane_dim]
    lane_seeds = lane_seeds if lane_seeds is not None else default_lane_seeds(seed, n)
    assert len(lane_seeds) == n
    if task.id == "stride_rmsnorm":
        h = tile_act(_lanes_matrix(lane_seeds, d["D"], device))
        w = (1.0 + 0.1 * torch.randn(d["D"], generator=_gen(seed ^ 0x5151, device), device=device)).float()
        return [h, w]
    if task.id == "stride_gemm_residual":
        h = tile_act(_lanes_matrix(lane_seeds, d["N"], device))
        x = tile_act(_lanes_matrix([s ^ 0x2A2A2A for s in lane_seeds], d["K"], device).to(torch.bfloat16))
        w = torch.randn(d["N"], d["K"], generator=_gen(seed ^ 0x7777, device), device=device) / math.sqrt(d["K"])
        return [h, tile_weight(w.to(torch.bfloat16)), x]
    if task.id == "stride_decode_attention":
        N = d["N"]
        pages = (N + 63) // 64
        nblocks = n * pages + 3
        k_pool = torch.randn(nblocks, 8, 64, 64, generator=_gen(seed ^ 0x1111, device), device=device).to(torch.bfloat16)
        v_pool = torch.randn(nblocks, 8, 64, 64, generator=_gen(seed ^ 0x2222, device), device=device).to(torch.bfloat16)
        perm = torch.randperm(nblocks, generator=_gen(perm_seed if perm_seed is not None else seed ^ 0x3333, "cpu"))
        table = torch.zeros(n, pages, dtype=torch.int32, device=device)
        q = torch.empty(n, 32, 64, device=device)
        lens = torch.empty(n, dtype=torch.int32, device=device)
        for r, s in enumerate(lane_seeds):
            gr = _gen(s, device)
            q[r] = torch.randn(32, 64, generator=gr, device=device)
            ln = int(torch.randint(1, N + 1, (1,), generator=_gen(s ^ 0x99, "cpu")))
            lens[r] = ln
            blocks = perm[r * pages:(r + 1) * pages].to(device)
            table[r] = blocks.to(torch.int32)
            # the row's own page content comes from its seed, so moving the row moves its data
            kr = torch.randn(pages, 8, 64, 64, generator=_gen(s ^ 0x4444, device), device=device).to(torch.bfloat16)
            vr = torch.randn(pages, 8, 64, 64, generator=_gen(s ^ 0x5555, device), device=device).to(torch.bfloat16)
            k_pool[blocks] = kr
            v_pool[blocks] = vr
        return [q, k_pool, v_pool, table, lens]
    raise KeyError(task.id)


def to_f64(inputs):
    return [t.double() if t.is_floating_point() else t for t in inputs]
