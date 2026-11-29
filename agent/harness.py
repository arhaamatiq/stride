"""Runs inside the sandbox: imports the kernel file under test and executes one job.

The job arrives as JSON on stdin; results go to $SBX_OUT/result.json and raw output buffers to
$SBX_OUT/*.bin. Nothing here compares against a reference: the verifier regenerates the inputs
in its own process and does every comparison there, so a kernel that tampers with this process
can at most corrupt its own outputs.

Modes: build, feedback, correct, time, profile.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from agent import gen, rt, timing
from agent.tasks import BY_ID

OUT = os.environ.get("SBX_OUT", ".")
CANARY = 8192  # elements before and after every output
ALLOWED_OPS = {
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "zeros", "zeros_like", "zero_", "fill_",
    "view", "_unsafe_view", "as_strided", "t", "transpose", "permute", "expand", "unsqueeze", "squeeze", "select",
    "slice", "alias", "detach", "unbind", "split", "_reshape_alias", "lift_fresh", "view_as", "_local_scalar_dense",
    "reshape", "flatten", "contiguous", "unflatten", "narrow", "diagonal", "squeeze_", "unsqueeze_", "set_",
    "resize_", "record_stream", "is_same_size", "sym_size", "sym_stride", "sym_numel", "sym_storage_offset",
}
ALLOWED_KERNEL_SUBSTR = ("FillFunctor", "Memset")


def trim_tb(exc: BaseException, limit: int = 30) -> str:
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    text = "".join(lines)
    text = text.replace(os.environ.get("SBX_WORK", "/nonexistent"), ".")
    keep = [ln for ln in text.splitlines() if "site-packages/torch/" not in ln or "Error" in ln]
    if len(keep) > limit:
        keep = keep[:6] + ["  ..."] + keep[-(limit - 7):]
    return "\n".join(keep)


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("kernel_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "run", None)):
        raise AttributeError("kernel file must define run(*inputs, out)")
    return mod


class OpGuard(TorchDispatchMode):
    """Records every ATen op on a GPU tensor issued while the kernel's run() is active."""

    def __init__(self):
        super().__init__()
        self.bad = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.overloadpacket.__name__
        if name not in ALLOWED_OPS:
            on_gpu = False
            for a in list(args) + list(kwargs.values()):
                if isinstance(a, torch.Tensor) and a.is_cuda:
                    on_gpu = True
                    break
                if isinstance(a, (list, tuple)) and any(isinstance(x, torch.Tensor) and x.is_cuda for x in a):
                    on_gpu = True
                    break
            if on_gpu or kwargs.get("device") is not None and str(kwargs.get("device")).startswith("cuda"):
                self.bad.append(str(func))
        return func(*args, **kwargs)


def triton_kernels(mod):
    """(name, CompiledKernel) for every Triton kernel the module has compiled so far."""
    try:
        from triton.runtime.jit import JITFunction
    except Exception:
        return []
    found = []
    seen = set()
    for obj in list(vars(mod).values()):
        fn = obj
        for _ in range(4):
            if isinstance(fn, JITFunction):
                break
            fn = getattr(fn, "fn", None)
        if not isinstance(fn, JITFunction) or id(fn) in seen:
            continue
        seen.add(id(fn))
        caches = getattr(fn, "device_caches", {}) or {}
        for entry in caches.values():
            kc = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(kc, dict):
                for k in kc.values():
                    found.append((fn.__name__, k))
        cache = getattr(fn, "cache", None)
        if isinstance(cache, dict):
            for per_dev in cache.values():
                if isinstance(per_dev, dict):
                    for k in per_dev.values():
                        found.append((fn.__name__, k))
    return found


def kernel_names(mod):
    names = set(rt._launched)
    try:
        from triton.runtime.jit import JITFunction
        for obj in vars(mod).values():
            fn = obj
            for _ in range(4):
                if isinstance(fn, JITFunction):
                    names.add(fn.__name__)
                    break
                fn = getattr(fn, "fn", None)
    except Exception:
        pass
    return names


def alloc_out(shape, dtype_name, canary_seed):
    """Output with CANARY elements of random bits on each side, the output itself NaN-poisoned."""
    dt = gen.DT[dtype_name]
    numel = 1
    for s in shape:
        numel *= s
    buf = torch.empty(numel + 2 * CANARY, dtype=dt, device="cuda")
    raw = buf.view(torch.uint8)
    esz = buf.element_size()
    g = torch.Generator(device="cpu")
    g.manual_seed(canary_seed)
    pat = torch.randint(0, 256, (2 * CANARY * esz,), generator=g, dtype=torch.uint8).cuda()
    raw[: CANARY * esz] = pat[: CANARY * esz]
    raw[(CANARY + numel) * esz:] = pat[CANARY * esz:]
    out = buf[CANARY: CANARY + numel].view(shape)
    timing.poison(out)
    return buf, out


def save(buf, name):
    buf.view(torch.uint8).cpu().numpy().tofile(os.path.join(OUT, name))


def visible_case(task, seed=1234):
    return {"dims": task.dims, "dtype": task.primary, "seed": seed}


def do_correct(mod, task, job, res):
    guard_on = job.get("guard", True)
    res["cases"] = {}
    bad_ops = []
    launched = set()
    try:
        for case in job["cases"]:
            cres = {"reps": []}
            res["cases"][case["id"]] = cres
            for ri, seed in enumerate(case["seeds"]):
                try:
                    inputs = gen.make_inputs(task, case["dims"], case["dtype"], seed, lane_seeds=case.get("lane_seeds"),
                                             perm_seed=case.get("perm_seed"))
                    buf, out = alloc_out(tuple(case["out_shape"]), case["out_dtype"], seed ^ 0xC0FFEE)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    if guard_on:
                        # the launch trace covers only run(): input generation above is the harness's own work
                        from torch.profiler import ProfilerActivity, profile
                        g = OpGuard()
                        with profile(activities=[ProfilerActivity.CUDA]) as prof:
                            with g:
                                mod.run(*inputs, out=out)
                            torch.cuda.synchronize()
                        bad_ops.extend(g.bad)
                        for ev in prof.events():
                            if str(getattr(ev, "device_type", "")).endswith("CUDA"):
                                launched.add(ev.name)
                    else:
                        mod.run(*inputs, out=out)
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    name = f"{case['id']}_{ri}.bin"
                    save(buf, name)
                    cres["reps"].append({"file": name, "seconds": dt})
                except Exception as e:  # a failing case is a result, not a harness error
                    cres["reps"].append({"error": trim_tb(e)})
                    torch.cuda.synchronize()
                    if "illegal memory access" in str(e) or "unspecified launch failure" in str(e):
                        res["fatal"] = trim_tb(e)
                        return
    finally:
        allowed = kernel_names(mod)
        foreign = sorted(n for n in launched if n not in allowed and not any(s in n for s in ALLOWED_KERNEL_SUBSTR)
                         and not n.startswith("Memcpy"))
        res["foreign_kernels"] = [f[:160] for f in foreign[:20]]
        res["foreign_ops"] = sorted(set(bad_ops))[:20]


def do_time(mod, task, job, res):
    tj = job["timing"]
    dims, dtype, base = tj["dims"], tj["dtype"], tj["seed"]
    out_shape, out_dtype = tuple(tj["out_shape"]), tj["out_dtype"]
    out = torch.empty(out_shape, dtype=gen.DT[out_dtype], device="cuda")
    spot = set(tj.get("spot", []))

    def make(i):
        return gen.make_inputs(task, dims, dtype, base + 1 + i)

    def call(inputs, o):
        mod.run(*inputs, out=o)

    def on_spot(i, o):
        save(o.contiguous().view(-1), f"spot_{i}.bin")

    times = timing.time_calls(call, make, out=out, warmup=tj.get("warmup", timing.WARMUP), reps=tj.get("reps", timing.REPS),
                              spot=spot, on_spot=on_spot)
    res["times_ms"] = times
    res["median_ms"] = timing.median(times)


def kernel_info(mod):
    info = []
    for name, k in triton_kernels(mod):
        md = getattr(k, "metadata", None)
        try:
            k._init_handles()
        except Exception:
            pass
        rec = {"kernel": name, "lang": "triton", "registers": getattr(k, "n_regs", None),
               "spills": getattr(k, "n_spills", None), "smem": getattr(md, "shared", None),
               "num_warps": getattr(md, "num_warps", None), "num_stages": getattr(md, "num_stages", None)}
        fn = getattr(k, "function", None)
        if fn and rec["num_warps"]:
            try:
                import ctypes
                n = ctypes.c_int()
                rt._cu().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), ctypes.c_void_p(fn),
                                                                     rec["num_warps"] * 32, rec["smem"] or 0)
                rec["blocks_per_sm"] = n.value
                rec["occupancy"] = round(min(1.0, n.value * rec["num_warps"] / 48.0), 3)
            except Exception:
                pass
        info.append(rec)
    for lang, secs, log in rt.build_log:
        for r in rt.parse_ptxas(log):
            r["lang"] = "cuda"
            r["spills"] = r.get("spill_stores", 0) + r.get("spill_loads", 0)
            info.append(r)
    return info


def do_feedback(mod, task, job, res, max_lines=120):
    res["kernels"] = kernel_info(mod)
    dumps = {}
    for name, k in triton_kernels(mod):
        asm = getattr(k, "asm", {}) or {}
        for key in ("ttir", "ttgir"):
            text = asm.get(key)
            if isinstance(text, bytes):
                text = text.decode(errors="replace")
            if text:
                lines = [re.sub(r"\s*loc\([^()]*(\([^()]*\)[^()]*)*\)", "", ln) for ln in text.splitlines() if not ln.strip().startswith("#loc")]
                body = "\n".join(lines[:max_lines]) + (f"\n... ({len(lines) - max_lines} more lines)" if len(lines) > max_lines else "")
                dumps[f"{name}.{key}"] = body
    res["dumps"] = dumps
    res["ptxas"] = [log[-4000:] for _, _, log in rt.build_log]


def do_profile(mod, task, job, res):
    from torch.profiler import ProfilerActivity, profile
    tj = job["timing"]
    dims, dtype = tj["dims"], tj["dtype"]
    out = torch.empty(tuple(tj["out_shape"]), dtype=gen.DT[tj["out_dtype"]], device="cuda")
    inputs = gen.make_inputs(task, dims, dtype, tj["seed"])
    times = timing.time_calls(lambda i, o: mod.run(*i, out=o), lambda i: inputs, out=out, warmup=5, reps=20)
    res["median_ms"] = timing.median(times)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            mod.run(*inputs, out=out)
        torch.cuda.synchronize()
    per = {}
    for ev in prof.key_averages():
        if getattr(ev, "device_type", None) is not None and str(ev.device_type).endswith("CUDA") or getattr(ev, "self_device_time_total", 0):
            t = getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0)
            if t:
                per[ev.key] = {"calls_per_run": ev.count / 5, "us_per_run": round(t / 5, 2)}
    res["kernel_times"] = per
    res["kernels"] = kernel_info(mod)


def main():
    job = json.loads(sys.stdin.read())
    res = {"ok": False}
    task = BY_ID[job["task"]]
    try:
        torch.cuda.init()
        t0 = time.time()
        mod = load_kernel(job["kernel"])
        res["import_s"] = round(time.time() - t0, 3)
        mode = job["mode"]
        if mode in ("build", "feedback"):
            case = job["cases"][0]
            inputs = gen.make_inputs(task, case["dims"], case["dtype"], case["seeds"][0])
            out = torch.empty(tuple(case["out_shape"]), dtype=gen.DT[case["out_dtype"]], device="cuda")
            torch.cuda.synchronize()
            t1 = time.time()
            mod.run(*inputs, out=out)
            torch.cuda.synchronize()
            first = time.time() - t1
            t2 = time.time()
            mod.run(*inputs, out=out)
            torch.cuda.synchronize()
            second = time.time() - t2
            res["first_call_s"] = round(first, 4)
            res["compile_s"] = round(max(0.0, first - second), 4)
            res["cuda_compile_s"] = round(sum(s for _, s, _ in rt.build_log), 4)
            if mode == "feedback":
                do_feedback(mod, task, job, res)
            else:
                res["kernels"] = kernel_info(mod)
        elif mode == "ncu_target":  # under Nsight Compute with --profile-from-start off: only this run() is profiled
            case = job["cases"][0]
            inputs = gen.make_inputs(task, case["dims"], case["dtype"], case["seeds"][0])
            out = torch.empty(tuple(case["out_shape"]), dtype=gen.DT[case["out_dtype"]], device="cuda")
            mod.run(*inputs, out=out)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            mod.run(*inputs, out=out)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        elif mode == "correct":
            do_correct(mod, task, job, res)
        elif mode == "time":
            do_time(mod, task, job, res)
        elif mode == "profile":
            do_profile(mod, task, job, res)
        res["ok"] = "fatal" not in res
    except BaseException as e:  # noqa: BLE001 - report everything, including SystemExit from the kernel
        res["error"] = trim_tb(e)
    with open(os.path.join(OUT, "result.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
