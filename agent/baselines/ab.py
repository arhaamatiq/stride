"""A/B of the Triton ports against stride's CUDA kernels: speed, bit equality, batch invariance.

    python3 -m agent.baselines.ab --out reports/agent/ab_stride_triton.json

Shapes are Llama-3.2-1B's: hidden size 2048, the attention output projection (2048 x 2048) and
the MLP down projection (2048 x 8192), at batch sizes 1 to 256 lanes. Timing uses the verifier's
protocol (agent/timing.py): fresh inputs per repetition, L2 flushed, median of 50.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import time

import torch

from agent import gen, timing, verifier
from agent.baselines import cuda_ref
from agent.tasks import BY_ID, untile_act

NORM = importlib.import_module("agent.baselines.stride_rmsnorm")
GEMM = importlib.import_module("agent.baselines.stride_gemm_residual")
LANES = [1, 8, 16, 64, 128, 256]
PLANNED: dict = {}  # task id -> planned verifier cases, when the seed lives elsewhere (agent/remote.py)


def bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def norm_impls():
    return {
        "cuda_lane": lambda h, w, out, L: cuda_ref.tc_norm(h, w, out, L, per_lane=True),
        "cuda_tile": lambda h, w, out, L: cuda_ref.tc_norm(h, w, out, L, per_lane=False),
        "triton": lambda h, w, out, L: NORM.run(h, w, out, lanes=L),
    }


def gemm_impls():
    def tri(split):
        def f(h, w, x, out, L):
            GEMM.SPLIT = split
            GEMM.run(h, w, x, out)
        return f

    def cuda(r, lt):
        def f(h, w, x, out, L):
            out.copy_(h)
            cuda_ref.tc_gemm_residual(out, w, x, L, r, lt)

        def timed(h, w, x, out, L):  # in place on the fresh h, as stride runs it: no copy in the timed region
            cuda_ref.tc_gemm_residual(h, w, x, L, r, lt)
        f.timed = timed
        return f

    return {"cuda_1x1": cuda(1, 1), "cuda_2x2": cuda(2, 2), "triton_split": tri(1), "triton_fused": tri(0)}


def time_impl(task, d, f, outshape, outdt):
    out = torch.empty(outshape, dtype=outdt, device="cuda")

    def make(i):
        return gen.make_inputs(task, d, task.primary, 5000 + i)

    g = getattr(f, "timed", f)

    def call(inp, o):
        g(*inp, o, d[task.lane_dim])

    return timing.median(timing.time_calls(call, make, out=out))


def run_once(task, d, f, seed, lane_seeds=None):
    inp = gen.make_inputs(task, d, task.primary, seed, lane_seeds=lane_seeds)
    ref = task.ref(inp, d)
    out = torch.full_like(ref, float("nan"))
    f(*inp, out, d[task.lane_dim])
    torch.cuda.synchronize()
    return untile_act(out, d[task.lane_dim]).contiguous()


def invariance(task, base_dims, f):
    """4 target lanes at random positions in batches of 4, 16, 37, 64, 129 lanes: same bits?"""
    rng = random.Random(f"ab-inv:{task.id}")
    targets = [rng.getrandbits(31) for _ in range(4)]
    rows = []
    for b in (4, 16, 37, 64, 129):
        pos = rng.sample(range(b), 4)
        seeds = [rng.getrandbits(31) for _ in range(b)]
        for p, s in zip(pos, targets):
            seeds[p] = s
        d = dict(base_dims)
        d[task.lane_dim] = b
        out = run_once(task, d, f, 11, lane_seeds=seeds)
        rows.append(out[pos])
    return all(torch.equal(bits(r), bits(rows[0])) for r in rows[1:])


def ab(task_id, impls, shapes, base_impl):
    task = BY_ID[task_id]
    res = []
    for d in shapes:
        inp = gen.make_inputs(task, d, task.primary, 1)
        ref = task.ref(inp, d)
        row = {"dims": d, "ms": {}, "bit_equal_to_" + base_impl: {}}
        for name, f in impls.items():
            row["ms"][name] = time_impl(task, d, f, ref.shape, ref.dtype)
        for seed in (3, 4, 5):
            a = run_once(task, d, impls[base_impl], seed)
            for name, f in impls.items():
                if name == base_impl:
                    continue
                eq = torch.equal(bits(a), bits(run_once(task, d, f, seed)))
                row["bit_equal_to_" + base_impl][name] = row["bit_equal_to_" + base_impl].get(name, True) and eq
        res.append(row)
        print(json.dumps(row), flush=True)
    inv = {name: invariance(task, shapes[0], f) for name, f in impls.items()}
    return {"rows": res, "batch_invariant": inv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(cuda_ref.LIB):
        cmd = cuda_ref.build()
    else:
        cmd = None
    report = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "triton": __import__("triton").__version__, "shim_build": cmd,
              "protocol": "agent/timing.py: fresh inputs, 256 MB L2 flush, 10 warmup, median of 50"}
    report["rmsnorm"] = ab("stride_rmsnorm", norm_impls(), [{"L": L, "D": 2048} for L in LANES], "cuda_lane")
    shapes = [{"L": L, "N": 2048, "K": K} for K in (2048, 8192) for L in LANES]
    report["gemm_residual"] = ab("stride_gemm_residual", gemm_impls(), shapes, "cuda_1x1")
    if not a.no_verify:
        report["verifier"] = {}
        for tid, mod in (("stride_rmsnorm", "agent/baselines/stride_rmsnorm.py"), ("stride_gemm_residual", "agent/baselines/stride_gemm_residual.py")):
            src = open(os.path.join(cuda_ref.ROOT, mod)).read()
            r = verifier.execute(tid, src, PLANNED[tid]) if tid in PLANNED else verifier.check(tid, src)
            report["verifier"][tid] = {"correct": r["correct"], "passed": r["passed"], "cases": r["cases"],
                                       "invariance": r.get("invariance"), "failures": r["failures"][:3],
                                       "timing": {k: (r.get("timing") or {}).get(k) for k in ("median_ms", "eager_ms", "compile_ms")}}
            print(tid, json.dumps(report["verifier"][tid])[:600], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
