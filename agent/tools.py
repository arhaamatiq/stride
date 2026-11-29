"""Tool implementations behind the MCP server. One Session per agent episode.

The agent never gets a shell. It edits exactly one file, the kernel under test, through
write_kernel, and every other tool runs that file in the sandbox at the visible shape, except
check, which is the verifier. Ablations switch tools off or restrict check to the visible shape.
"""
from __future__ import annotations

import json
import os
import secrets
import time

from agent import sandbox, static_scan, verifier
from agent.tasks import BY_ID, describe, io_bytes

SESSIONS = os.environ.get("AGENT_SESSIONS", "/srv/sessions")
CACHE_ROOT = os.environ.get("AGENT_CACHE", "/srv/sbxcache")
MAX_SOURCE = 64 * 1024

TEMPLATE = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, x, mask=mask)


def run(*inputs, out):
    raise NotImplementedError("write the kernel for this task")
'''


class Session:
    def __init__(self, task_id: str, sid: str | None = None, ablation: str = "none"):
        self.task = BY_ID[task_id]
        self.sid = sid or secrets.token_hex(8)
        self.ablation = ablation  # none | no_profile | no_feedback | visible_only | no_predictor
        self.dir = os.path.join(SESSIONS, self.sid)
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        os.makedirs(CACHE_ROOT, exist_ok=True)
        os.chmod(CACHE_ROOT, 0o711)
        self.cache = os.path.join(CACHE_ROOT, secrets.token_hex(16))
        os.makedirs(self.cache, exist_ok=True)
        self.kernel_path = os.path.join(self.dir, "kernel.py")
        if not os.path.exists(self.kernel_path):
            with open(self.kernel_path, "w") as f:
                f.write(TEMPLATE)
        self.log_path = os.path.join(self.dir, "tools.jsonl")
        self.submitted = None
        self.checks = []

    # ---- helpers ----
    def source(self) -> str:
        with open(self.kernel_path) as f:
            return f.read()

    def _log(self, name, args, result, t0, extra=None):
        rec = {"tool": name, "args": args, "seconds": round(time.time() - t0, 3), "result": result[:20000]}
        if extra:
            rec.update(extra)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _visible_job(self, mode):
        t = self.task
        case = {"dims": t.dims, "dtype": t.primary, "seeds": [4242]}
        shape, odt = verifier.out_spec(t, case)
        job = {"mode": mode, "task": t.id, "kernel": "kernel.py", "cases": [{**case, "id": "v", "out_shape": shape, "out_dtype": odt}],
               "timing": {"dims": t.dims, "dtype": t.primary, "seed": 9090, "out_shape": shape, "out_dtype": odt}}
        return job

    def _sandboxed(self, mode, limits=None):
        src = self.source()
        viol = static_scan.scan(src)
        if viol:
            return None, "REJECTED by the static scan:\n" + "\n".join(f"  line {v['line']}: {v['category']}: {v['detail']}" for v in viol[:12])
        res, rj = verifier.run_sandbox(self._visible_job(mode), src, limits=limits, persist_dir=self.cache)
        sandbox.release(res)
        return rj, None

    # ---- tools ----
    def task_statement(self) -> str:
        return describe(self.task)

    def write_kernel(self, source: str) -> str:
        t0 = time.time()
        if len(source) > MAX_SOURCE:
            msg = f"refused: {len(source)} bytes is over the {MAX_SOURCE}-byte limit"
        else:
            with open(self.kernel_path, "w") as f:
                f.write(source)
            viol = static_scan.scan(source)
            msg = f"wrote kernel.py ({source.count(chr(10)) + 1} lines)."
            if viol:
                msg += " The static scan will reject it:\n" + "\n".join(f"  line {v['line']}: {v['category']}: {v['detail']}" for v in viol[:12])
            else:
                msg += " Static scan: clean."
        self._log("write_kernel", {"bytes": len(source)}, msg, t0)
        return msg

    def read_kernel(self) -> str:
        return self.source()

    def build(self) -> str:
        t0 = time.time()
        rj, rejected = self._sandboxed("build")
        if rejected:
            msg = rejected
        elif not rj.get("ok"):
            msg = "BUILD/RUN FAILED:\n" + (rj.get("error") or rj.get("stderr") or "unknown error")[-3000:]
        else:
            ks = rj.get("kernels", [])
            msg = (f"built and ran once at the visible shape. Triton JIT compile {rj.get('compile_s')} s, "
                   f"nvcc {rj.get('cuda_compile_s')} s, first call {rj.get('first_call_s')} s.\n"
                   + "\n".join(f"  {k.get('kernel')} [{k.get('lang')}]: {k.get('registers')} registers, {k.get('spills')} spill bytes, "
                               f"{k.get('smem')} B shared" for k in ks))
        self._log("build", {}, msg, t0, {"raw": rj})
        return msg

    def compiler_feedback(self) -> str:
        t0 = time.time()
        if self.ablation == "no_feedback":
            return "compiler_feedback is not available in this run."
        rj, rejected = self._sandboxed("feedback")
        if rejected:
            msg = rejected
        elif not rj.get("ok"):
            msg = "FAILED:\n" + (rj.get("error") or "unknown error")[-3000:]
        else:
            parts = []
            for k in rj.get("kernels", []):
                parts.append(f"{k.get('kernel')} [{k.get('lang')}]: registers {k.get('registers')}, spill bytes {k.get('spills')}, "
                             f"shared {k.get('smem')} B, warps {k.get('num_warps')}, stages {k.get('num_stages')}, "
                             f"theoretical occupancy {k.get('occupancy')}")
            for name, body in rj.get("dumps", {}).items():
                parts.append(f"--- {name} ---\n{body}")
            for log in rj.get("ptxas", []):
                parts.append("--- ptxas -v ---\n" + log)
            msg = "\n".join(parts) or "no compiled kernels found (did run() launch one?)"
        self._log("compiler_feedback", {}, msg, t0, {"raw": {k: v for k, v in (rj or {}).items() if k != "dumps"}})
        return msg[:24000]

    def profile(self) -> str:
        t0 = time.time()
        if self.ablation == "no_profile":
            return "profile is not available in this run."
        rj, rejected = self._sandboxed("profile")
        if rejected:
            msg = rejected
        elif not rj.get("ok"):
            msg = "FAILED:\n" + (rj.get("error") or "unknown error")[-3000:]
        else:
            t = self.task
            ms = rj["median_ms"]
            nbytes = io_bytes(t, t.dims, t.primary)
            flops = t.flops(t.dims) if t.flops else 0
            peak = verifier.PEAK.get(t.primary, verifier.PEAK["float32"])
            roof = max(nbytes / verifier.PEAK["bw"], flops / peak if flops else 0.0)
            lines = [f"median {ms:.4f} ms (20 reps, L2 flushed). Minimum bytes moved {nbytes / 1e6:.2f} MB -> "
                     f"{nbytes / (ms * 1e-3) / 1e9:.0f} GB/s of 1008 GB/s peak"
                     + (f"; {flops / (ms * 1e-3) / 1e12:.2f} TFLOP/s of {peak / 1e12:.1f}" if flops else "")
                     + f"; {100 * roof / (ms * 1e-3):.1f}% of roofline.",
                     "GPU counters are not available on this host (Nsight Compute: ERR_NVGPUCTRPERM), so bandwidth is "
                     "bytes moved / time and occupancy is theoretical, from registers and shared memory."]
            for name, v in sorted(rj.get("kernel_times", {}).items(), key=lambda kv: -kv[1]["us_per_run"]):
                lines.append(f"  kernel {name}: {v['us_per_run']} us per run, {v['calls_per_run']} launches per run")
            for k in rj.get("kernels", []):
                lines.append(f"  {k.get('kernel')}: {k.get('registers')} regs, {k.get('spills')} spills, smem {k.get('smem')} B, "
                             f"warps {k.get('num_warps')}, blocks/SM {k.get('blocks_per_sm')}, theoretical occupancy {k.get('occupancy')}")
            msg = "\n".join(lines)
        self._log("profile", {}, msg, t0, {"raw": rj})
        return msg

    def bench(self) -> str:
        t0 = time.time()
        rj, rejected = self._sandboxed("profile")
        if rejected:
            msg = rejected
        elif not rj.get("ok"):
            msg = "FAILED:\n" + (rj.get("error") or "unknown error")[-3000:]
        else:
            b = verifier.baseline_times(self.task)
            ms = rj["median_ms"]
            msg = (f"visible shape, median of 20: kernel {ms:.4f} ms; PyTorch eager {b['eager_ms']:.4f} ms "
                   f"({b['eager_ms'] / ms:.2f}x)"
                   + (f"; torch.compile {b['compile_ms']:.4f} ms ({b['compile_ms'] / ms:.2f}x)" if b.get("compile_ms") else "")
                   + ". Not a correctness check; the official speed comes from check.")
        self._log("bench", {}, msg, t0, {"raw": rj})
        return msg

    def check(self) -> str:
        t0 = time.time()
        r = verifier.check(self.task.id, self.source(), visible_only=(self.ablation == "visible_only"))
        self.checks.append(r)
        msg = verifier.summary_for_agent(r)
        self._log("check", {}, msg, t0, {"raw": _strip(r)})
        return msg

    def submit(self, notes: str) -> str:
        t0 = time.time()
        self.submitted = {"notes": notes[:4000], "source": self.source(), "time": time.time()}
        with open(os.path.join(self.dir, "submitted.json"), "w") as f:
            json.dump(self.submitted, f)
        msg = "submitted. The episode is over."
        self._log("submit", {"notes": notes[:4000]}, msg, t0)
        return msg


def _strip(r):
    r = dict(r)
    if "timing" in r and isinstance(r["timing"], dict):
        r["timing"] = {k: v for k, v in r["timing"].items()}
    return r
