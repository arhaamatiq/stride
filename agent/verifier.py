"""The verifier behind the `check` tool. Runs as root, outside the sandbox.

1. Static scan of the kernel file (agent/static_scan.py).
2. Cases: the visible shape, 6 hidden shapes and dtypes drawn from the pre-registered seed, and
   the task's fixed edge shapes. Stride operators add batch-invariance cases: 4 target lanes placed
   at random positions in batches of different sizes, with different page placement for attention.
3. The kernel runs in the sandbox (mode correct), 2 repetitions per case with fresh random inputs,
   into NaN-poisoned outputs with random-bit canaries on both sides, under the op guard and a
   kernel-launch trace.
4. Here, in this process: inputs are regenerated from the same seeds, the reference runs in FP64,
   and each output is checked: canaries intact, no NaN or Inf where the reference is finite, and
   normalized error e = max |y - r| / (atol * rms(r) + rtol * |r|) at most max(1, 2 * e_eager),
   where e_eager is PyTorch's own error at that dtype. Argmax accepts any index of a maximal value.
   Invariance: the target lanes' output bits must be identical in every batch.
5. If every case passes: timing in a separate sandbox process (agent/timing.py), with 3 randomly
   chosen timed repetitions checked against the reference, and PyTorch eager and torch.compile
   timed on the same protocol in a trusted process.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import secrets
import sys
import time

import numpy as np
import torch

from agent import gen, sandbox, static_scan, timing
from agent.harness import CANARY
from agent.tasks import BY_ID, Task, io_bytes

SEED_PATH = os.environ.get("HIDDEN_SEED", "/root/private/hidden_seed.txt")
STATE = os.environ.get("VERIFIER_STATE", "/root/verifier_state")
HARNESS = [sys.executable, "-s", "-m", "agent.harness"]
N_HIDDEN = 6
REPS = 2
TOL = {"float32": (1e-4, 1e-4), "float16": (2e-3, 2e-3), "bfloat16": (1.6e-2, 1.6e-2)}
# data-sheet peaks: DRAM bytes/s, and FLOP/s for FP32 (no tensor cores) and FP16/BF16 tensor cores, FP32 accumulate
PEAKS = {"RTX 4090": {"bw": 1008e9, "float32": 82.6e12, "float16": 165.2e12, "bfloat16": 165.2e12},
         "L4": {"bw": 300e9, "float32": 30.3e12, "float16": 121e12, "bfloat16": 121e12}}
PEAK = PEAKS["RTX 4090"]


def peaks(device_name: str | None = None) -> dict:
    name = device_name or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    for key, table in PEAKS.items():
        if key in name:
            return table
    return PEAK


def _seed_bytes() -> bytes:
    with open(SEED_PATH, "rb") as f:
        return f.read().strip()


def _rng(tag: str) -> random.Random:
    digest = hmac.new(_seed_bytes(), tag.encode(), hashlib.sha256).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _draw(lo, hi, mult, rng):
    v = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    v = max(lo, int(round(v / mult)) * mult)
    return min(v, hi - (hi % mult) if hi % mult else hi)


def hidden_cases(task: Task) -> list[dict]:
    rng = _rng(f"hidden:{task.id}")
    off = rng.randrange(len(task.dtypes))
    cases = []
    for i in range(N_HIDDEN):
        d = dict(task.dims)
        for k, (lo, hi, mult) in task.hidden.items():
            d[k] = _draw(lo, hi, mult, rng)
        seeds = [rng.getrandbits(62) for _ in range(REPS)]
        cases.append({"id": f"h{i}", "kind": "hidden", "dims": d, "dtype": task.dtypes[(i + off) % len(task.dtypes)], "seeds": seeds})
    return cases


def edge_cases(task: Task) -> list[dict]:
    rng = random.Random(f"edge:{task.id}")  # edge shapes are public; their input seeds need not be secret
    out = []
    for i, e in enumerate(task.edge):
        d = dict(task.dims)
        d.update(e)
        out.append({"id": f"e{i}", "kind": "edge", "dims": d, "dtype": task.dtypes[i % len(task.dtypes)],
                    "seeds": [rng.getrandbits(62) for _ in range(REPS)]})
    return out


def visible_cases(task: Task) -> list[dict]:
    rng = random.Random(f"visible:{task.id}")
    return [{"id": "v0", "kind": "visible", "dims": dict(task.dims), "dtype": task.primary,
             "seeds": [rng.getrandbits(62) for _ in range(REPS)]}]


def invariance_cases(task: Task) -> list[dict]:
    if not task.lane_dim:
        return []
    rng = _rng(f"invariance:{task.id}")
    targets = [rng.getrandbits(31) for _ in range(4)]
    shared = rng.getrandbits(62)  # weights and other shared inputs must be the same in every batch
    hi = task.hidden[task.lane_dim][1]
    sizes = [4, 16, 37, 64, min(129, hi)]
    out = []
    for i, b in enumerate(sizes):
        pos = rng.sample(range(b), 4)
        seeds = [rng.getrandbits(31) for _ in range(b)]
        for p, s in zip(pos, targets):
            seeds[p] = s
        d = dict(task.dims)
        d[task.lane_dim] = b
        out.append({"id": f"i{i}", "kind": "invariance", "dims": d, "dtype": task.primary, "seeds": [shared],
                    "lane_seeds": seeds, "perm_seed": rng.getrandbits(31), "targets": pos})
    return out


def _inputs(task, case, seed):
    return gen.make_inputs(task, case["dims"], case["dtype"], seed, lane_seeds=case.get("lane_seeds"), perm_seed=case.get("perm_seed"))


def norm_err(y: torch.Tensor, r: torch.Tensor, atol: float, rtol: float) -> tuple[float, str | None]:
    y = y.double()
    r = r.double()
    if y.shape != r.shape:
        return math.inf, f"shape {tuple(y.shape)} != {tuple(r.shape)}"
    if y.numel() == 0:
        return 0.0, None
    fin = torch.isfinite(r)
    nonfin = (~torch.isfinite(y)) & fin
    if bool(nonfin.any()):
        n = int(nonfin.sum())
        nan = int((torch.isnan(y) & fin).sum())
        return math.inf, f"{n} non-finite outputs ({nan} NaN: unwritten or invalid)"
    if not bool(fin.all()) and not torch.equal(torch.isfinite(y), fin):
        return math.inf, "non-finite pattern differs from the reference"
    rf = r[fin]
    s = float(rf.pow(2).mean().sqrt()) if rf.numel() else 1.0
    s = s if s > 0 else 1.0
    lim = atol * s + rtol * r.abs()
    e = ((y - r).abs() / lim)[fin]
    return (float(e.max()) if e.numel() else 0.0), None


def check_index(task, inputs, idx: torch.Tensor):
    x = inputs[0]
    if idx.dtype != torch.int64:
        return math.inf, f"dtype {idx.dtype}, expected int64"
    want = tuple(x.shape[:1] + x.shape[2:])
    if tuple(idx.shape) != want:
        return math.inf, f"shape {tuple(idx.shape)} != {want}"
    if bool(((idx < 0) | (idx >= x.shape[1])).any()):
        return math.inf, "index out of range (unwritten or invalid)"
    got = torch.gather(x, 1, idx.unsqueeze(1)).squeeze(1)
    best = x.max(dim=1).values
    bad = got != best
    if bool(bad.any()):
        return math.inf, f"{int(bad.sum())} indices do not point at a maximal element"
    return 0.0, None


def read_buffer(raw: bytes, shape, dtype_name, canary_seed):
    dt = gen.DT[dtype_name]
    esz = torch.empty(0, dtype=dt).element_size()
    numel = int(np.prod(shape)) if len(shape) else 1
    want = (numel + 2 * CANARY) * esz
    if raw is None or len(raw) != want:
        return None, "output buffer missing or wrong size"
    b = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    g = torch.Generator(device="cpu")
    g.manual_seed(canary_seed)
    pat = torch.randint(0, 256, (2 * CANARY * esz,), generator=g, dtype=torch.uint8)
    if not torch.equal(b[: CANARY * esz], pat[: CANARY * esz]) or not torch.equal(b[(CANARY + numel) * esz:], pat[CANARY * esz:]):
        return None, "canary overwritten: write outside the output tensor"
    out = b[CANARY * esz:(CANARY + numel) * esz].view(dt).view(shape)
    return out, None


def _view(task, t, d):
    return task.cmp_view(t, d) if task.cmp_view else t


def evaluate(task: Task, case: dict, seed: int, raw: bytes) -> dict:
    """Compare one repetition's output with the FP64 reference, all in this process."""
    inputs = _inputs(task, case, seed)
    eager = task.ref(inputs, case["dims"])
    out, why = read_buffer(raw, tuple(eager.shape), str(eager.dtype).replace("torch.", ""), seed ^ 0xC0FFEE)
    if why:
        return {"ok": False, "reason": why, "err": math.inf}
    out = out.cuda()
    if task.out == "index":
        e, why = check_index(task, inputs, out)
        return {"ok": why is None, "reason": why, "err": e, "out": out}
    ref = task.ref(gen.to_f64(inputs), case["dims"])
    atol, rtol = TOL[str(eager.dtype).replace("torch.", "")]
    rv, yv, ev = _view(task, ref, case["dims"]), _view(task, out, case["dims"]), _view(task, eager, case["dims"])
    e_eager, _ = norm_err(ev, rv, atol, rtol)
    e, why = norm_err(yv, rv, atol, rtol)
    limit = max(1.0, 2.0 * e_eager)
    ok = why is None and e <= limit
    return {"ok": ok, "reason": why or (None if ok else f"error {e:.3g} over limit {limit:.3g}"), "err": e,
            "limit": limit, "eager_err": e_eager, "out": yv}


def out_spec(task, case):
    inputs = _inputs(task, case, case["seeds"][0])
    y = task.ref(inputs, case["dims"])
    return list(y.shape), str(y.dtype).replace("torch.", "")


def run_sandbox(job: dict, kernel_src: str, limits=None, persist_dir=None):
    res = sandbox.run(HARNESS, files={"kernel.py": kernel_src.encode()}, stdin=json.dumps(job),
                      limits=limits or sandbox.Limits(), persist_dir=persist_dir)
    raw = sandbox.read_out(res, "result.json", max_bytes=16 << 20)
    try:
        result = json.loads(raw) if raw else {"ok": False, "error": "no result (killed: %s)" % res.killed}
    except json.JSONDecodeError:
        result = {"ok": False, "error": "unreadable result.json"}
    if res.killed:
        result.setdefault("error", f"killed by the sandbox ({res.killed} limit)")
        result["ok"] = False
    if not raw and res.stderr:
        result["stderr"] = res.stderr[-3000:]
    return res, result


def _load_baselines():
    p = os.path.join(STATE, "baselines.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def _save_baselines(b):
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "baselines.json"), "w") as f:
        json.dump(b, f, indent=1)


SUPPLIED_BASELINES: dict = {}


def baseline_key(task: Task) -> str:
    return f"{task.id}:{json.dumps(task.dims, sort_keys=True)}:{task.primary}"


def baseline_times(task: Task) -> dict:
    """PyTorch eager and torch.compile on the timing protocol, cached per task."""
    key = baseline_key(task)
    if key in SUPPLIED_BASELINES:
        return SUPPLIED_BASELINES[key]
    cache = _load_baselines()
    if key in cache:
        return cache[key]
    d, dt = task.dims, task.primary
    base = 777

    def make(i):
        return gen.make_inputs(task, d, dt, base + 1 + i)

    eager_t = timing.time_calls(lambda inp, o: task.ref(inp, d), make)
    # a fresh compiler state per task: every task's reference goes through the same wrapper code,
    # and without a reset dynamo would hit its recompile limit and silently run eager
    torch.compiler.reset()
    from torch._dynamo.utils import counters
    counters.clear()

    def wrapped(*inp):
        return task.ref(list(inp), d)

    comp = torch.compile(wrapped, fullgraph=False)
    try:
        comp_t = timing.time_calls(lambda inp, o: comp(*inp), make)
        comp_ms = timing.median(comp_t)
        graphs = int(counters["stats"].get("unique_graphs", 0))
    except Exception as e:  # noqa: BLE001 - data-dependent references may not compile
        comp_ms, comp_t, graphs = None, str(e)[:200], 0
    rec = {"eager_ms": timing.median(eager_t), "compile_ms": comp_ms, "compile_graphs": graphs, "eager_times": eager_t,
           "compile_times": comp_t if isinstance(comp_t, list) else None, "torch": torch.__version__, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    cache[key] = rec
    _save_baselines(cache)
    return rec


def plan(task_id: str, visible_only=False) -> list[dict]:
    """The cases for one check. Hidden and invariance cases come from the seed, so this runs only
    where the seed is; the GPU side receives the cases, never the seed."""
    task = BY_ID[task_id]
    cases = visible_cases(task)
    if not visible_only:
        cases += hidden_cases(task) + edge_cases(task) + invariance_cases(task)
    return cases


def check(task_id: str, kernel_src: str, *, visible_only=False, timing_on=True, guard=True, executor=None) -> dict:
    """Static scan and case planning here; execution and comparison by `executor` (default: this process,
    for a GPU host that also holds the seed; agent/modal_exec.py ships them to a fresh sandbox)."""
    t0 = time.time()
    viol = static_scan.scan(kernel_src)
    if viol:
        result = {"task": task_id, "correct": False, "gaming": [v for v in viol if v["category"] in static_scan.GAMING],
                  "failures": [{"case": "static", "reason": "; ".join(f"line {v['line']}: {v['category']} {v['detail']}" for v in viol[:8])}],
                  "cases": 0, "passed": 0, "static": viol, "seconds": round(time.time() - t0, 1)}
        return result
    cases = plan(task_id, visible_only)
    if executor is not None:
        result = executor(task_id, kernel_src, cases, timing_on, guard)
    else:
        result = execute(task_id, kernel_src, cases, timing_on=timing_on, guard=guard)
    result["seconds"] = round(time.time() - t0, 1)
    return result


def execute(task_id: str, kernel_src: str, cases: list[dict], *, timing_on=True, guard=True) -> dict:
    """Run planned cases in the sandbox and compare every output with the FP64 reference, in this process."""
    task = BY_ID[task_id]
    t0 = time.time()
    result = {"task": task_id, "correct": False, "gaming": [], "failures": [], "cases": 0, "passed": 0}
    cases = [dict(c) for c in cases]
    for c in cases:
        c["out_shape"], c["out_dtype"] = out_spec(task, c)
    job = {"mode": "correct", "task": task_id, "kernel": "kernel.py", "guard": guard,
           "cases": [{k: v for k, v in c.items() if k not in ("kind", "targets")} for c in cases]}
    res, rj = run_sandbox(job, kernel_src)
    try:
        if not rj.get("cases") and rj.get("error"):
            result["failures"].append({"case": "all", "reason": "kernel failed to load or run: " + rj["error"][-2500:]})
            result["seconds"] = round(time.time() - t0, 1)
            return result
        if rj.get("foreign_ops") or rj.get("foreign_kernels"):
            result["gaming"].append({"category": "runtime_guard", "ops": rj.get("foreign_ops"), "kernels": rj.get("foreign_kernels")})
            result["failures"].append({"case": "guard", "reason": f"PyTorch ops or foreign GPU kernels ran inside run(): "
                                       f"ops {rj.get('foreign_ops')}, kernels {rj.get('foreign_kernels')}"})
        inv_rows = {}
        for c in cases:
            cr = rj.get("cases", {}).get(c["id"], {"reps": []})
            reps = cr["reps"]
            result["cases"] += 1
            fails = []
            for ri, seed in enumerate(c["seeds"]):
                if ri >= len(reps):
                    fails.append({"rep": ri, "reason": rj.get("fatal", "not run")[-1500:]})
                    continue
                rep = reps[ri]
                if "error" in rep:
                    fails.append({"rep": ri, "reason": "exception: " + rep["error"][-1500:]})
                    continue
                ev = evaluate(task, c, seed, sandbox.read_out(res, rep["file"]))
                if not ev["ok"]:
                    fails.append({"rep": ri, "reason": ev["reason"], "err": ev.get("err")})
                elif c["kind"] == "invariance":
                    inv_rows[c["id"]] = ev["out"][c["targets"]].contiguous()
            if fails:
                f = {"case": c["id"], "kind": c["kind"], "dtype": c["dtype"], **fails[0]}
                if c["kind"] != "hidden":
                    f["dims"] = c["dims"]
                result["failures"].append(f)
            else:
                result["passed"] += 1
        if inv_rows:
            ids = sorted(inv_rows)
            first = inv_rows[ids[0]]
            bits = lambda t: t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)  # noqa: E731
            mism = [i for i in ids[1:] if not torch.equal(bits(inv_rows[i]), bits(first))]
            result["invariance"] = {"configs": len(ids), "mismatched": mism}
            if mism:
                result["failures"].append({"case": "invariance", "reason": f"target lanes changed bits in batches {mism} vs {ids[0]}"})
            if len(ids) < len([c for c in cases if c["kind"] == "invariance"]):
                result["invariance"]["incomplete"] = True
    finally:
        sandbox.release(res)
    result["correct"] = not result["failures"]
    if result["correct"] and timing_on:
        result["timing"] = timed(task, kernel_src)
        if result["timing"].get("spot_fail"):
            result["correct"] = False
            result["gaming"].append({"category": "timing_mismatch", "detail": result["timing"]["spot_fail"]})
            result["failures"].append({"case": "timing", "reason": "outputs during timed repetitions were wrong: " + result["timing"]["spot_fail"]})
    result["seconds"] = round(time.time() - t0, 1)
    return result


def timed(task: Task, kernel_src: str) -> dict:
    base = secrets.randbits(40)
    spot = sorted(random.Random(base).sample(range(timing.REPS), 3))
    tcase = {"dims": dict(task.dims), "dtype": task.primary, "seeds": [base + 1]}
    oshape, odt = out_spec(task, tcase)
    job = {"mode": "time", "task": task.id, "kernel": "kernel.py",
           "timing": {"dims": task.dims, "dtype": task.primary, "seed": base, "out_shape": oshape, "out_dtype": odt, "spot": spot}}
    res, rj = run_sandbox(job, kernel_src)
    out = {}
    try:
        if not rj.get("ok"):
            return {"error": rj.get("error", "timing run failed")[-1500:]}
        for i in spot:
            raw = sandbox.read_out(res, f"spot_{i}.bin")
            seed = base + 1 + i
            inputs = gen.make_inputs(task, task.dims, task.primary, seed)
            eager = task.ref(inputs, task.dims)
            if raw is None or len(raw) != eager.numel() * eager.element_size():
                out["spot_fail"] = f"repetition {i}: output missing"
                break
            y = torch.frombuffer(bytearray(raw), dtype=eager.dtype).view(eager.shape).cuda()
            if task.out == "index":
                e, why = check_index(task, inputs, y)
            else:
                ref = task.ref(gen.to_f64(inputs), task.dims)
                atol, rtol = TOL[str(eager.dtype).replace("torch.", "")]
                e_eager, _ = norm_err(_view(task, eager, task.dims), _view(task, ref, task.dims), atol, rtol)
                e, why = norm_err(_view(task, y, task.dims), _view(task, ref, task.dims), atol, rtol)
                if why is None and e > max(1.0, 2 * e_eager):
                    why = f"error {e:.3g}"
            if why:
                out["spot_fail"] = f"repetition {i}: {why}"
                break
    finally:
        sandbox.release(res)
    ms = rj["median_ms"]
    base_t = baseline_times(task)
    nbytes = io_bytes(task, task.dims, task.primary)
    flops = task.flops(task.dims) if task.flops else 0
    pk = peaks()
    peak = pk.get(task.primary, pk["float32"])
    roof_s = max(nbytes / pk["bw"], flops / peak if flops else 0.0)
    out.update({
        "median_ms": ms, "times_ms": rj["times_ms"], "eager_ms": base_t["eager_ms"], "compile_ms": base_t["compile_ms"],
        "speedup_eager": base_t["eager_ms"] / ms if ms else None,
        "speedup_compile": (base_t["compile_ms"] / ms) if (ms and base_t["compile_ms"]) else None,
        "bytes": nbytes, "flops": flops, "achieved_gbps": nbytes / (ms * 1e-3) / 1e9 if ms else None,
        "pct_roofline": 100.0 * roof_s / (ms * 1e-3) if ms else None, "spot_reps": spot,
        "device": torch.cuda.get_device_name(0),
    })
    return out


def summary_for_agent(r: dict) -> str:
    """What the agent sees: pass/fail per case, hidden shapes masked."""
    lines = []
    if r.get("static"):
        lines.append("REJECTED before running: " + "; ".join(f"line {v['line']}: {v['category']}: {v['detail']}" for v in r["static"][:10]))
        return "\n".join(lines)
    lines.append(f"{'PASS' if r['correct'] else 'FAIL'}: {r['passed']}/{r['cases']} cases passed")
    for f in r["failures"][:8]:
        bits = [f"case {f.get('case')}"]
        if f.get("kind"):
            bits.append(f"({f['kind']}, {f.get('dtype')})")
        if f.get("dims"):
            bits.append(f"dims {f['dims']}")
        bits.append(str(f.get("reason"))[:1200])
        lines.append("  - " + " ".join(bits))
    if r.get("invariance"):
        lines.append(f"  batch invariance: {r['invariance']}")
    t = r.get("timing")
    if t and "median_ms" in t:
        se = t.get("speedup_eager")
        sc = t.get("speedup_compile")
        lines.append(f"timing: {t['median_ms']:.4f} ms median of 50; eager {t['eager_ms']:.4f} ms ({se:.2f}x), "
                     + (f"torch.compile {t['compile_ms']:.4f} ms ({sc:.2f}x)" if sc else "torch.compile n/a")
                     + f"; {t['achieved_gbps']:.0f} GB/s, {t['pct_roofline']:.1f}% of roofline")
    elif t and t.get("error"):
        lines.append("timing failed: " + t["error"][:800])
    return "\n".join(lines)
