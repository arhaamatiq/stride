"""Ledger rows for the kernel agent, read from artifacts under reports/agent/.

Called from scripts/build_ledger.py. Provenance comes from reports/agent/stages.jsonl (written by
scripts/agent/run_stop_a.sh and the agent run scripts). Gates: KA = verifier, sandbox and Triton
ports (stop point A); KB = agent runs (stop point B); KC = search and integration (stop point C).
"""
import json
import os
import re
import statistics


def _load_stages(L, root, art, sp):
    path = os.path.join(root, art, "stages.jsonl")
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            L.stages[sp + r["stage"]] = r


def add_rows(L, root):
    # RTX 4090 (rented host): ids as first recorded. L4 (sandboxed): the same rows under agent.l4.
    _stop_a(L, root, "reports/agent", "agent", "agent/", "scripts/agent/run_stop_a.sh")
    if os.path.isdir(os.path.join(root, "reports/agent/l4")):
        _stop_a(L, root, "reports/agent/l4", "agent.l4", "agent-l4/", "scripts/agent/run_l4_stop_a.py")
    _add_runs(L, root)


def _stop_a(L, root, art, P, SP, driver):
    _load_stages(L, root, art, SP)

    class _L:  # rewrites the stage names and id prefix used below
        def add(self, stage, id_, *rest):
            L.add(SP + stage.split("/", 1)[1], P + id_[len("agent"):], *rest)

        def load(self, path):
            return L.load(path)

        missing = L.missing
    L_ = _L()
    _stop_a_body(L_, root, art, driver)


def _stop_a_body(L, root, art, driver):

    env_path = os.path.join(root, art, "env/environment.txt")
    if os.path.exists(env_path):
        text = open(env_path).read()
        for key, pat in (("gpu", r"^(?:NVIDIA )?(GeForce [^,]+|RTX [^,]+|L4)\b"), ("driver", r"^NVIDIA [^,]+, ([\d.]+)"),
                         ("torch", r"torch (\S+)"), ("triton", r"triton (\S+)"), ("toolkit", r"release [\d.]+, V([\d.]+)")):
            m = re.search(pat, text, re.M)
            if m:
                L.add("agent/sandbox_selftest", f"agent.env.{key}", m.group(1), "", "KA", f"recorded by {os.path.basename(driver)}", driver,
                      f"{art}/env/environment.txt")
    else:
        L.missing.append(f"{art}/env/environment.txt")

    probe = os.path.join(root, art, "env/ncu_probe.txt")
    if os.path.exists(probe):
        t = open(probe).read()
        L.add("agent/ncu_probe", "agent.env.ncu_counters_available", "gpu__time_duration" in t, "bool", "KA",
              "Nsight Compute on a trivial kernel; ERR_NVGPUCTRPERM means GPU counters are denied to the container", f"{driver} ncu_probe",
              f"{art}/env/ncu_probe.txt")
        if "== --clock-control none" in t:
            default, unlocked = t.split("== --clock-control none")
            L.add("agent/ncu_probe", "agent.env.ncu_needs_unlocked_clocks", "gpu__time_duration" not in default and "gpu__time_duration" in unlocked,
                  "bool", "KA", "counters read only with --clock-control none: the profiler may not lock GPU clocks here", f"{driver} ncu_probe",
                  f"{art}/env/ncu_probe.txt")
    else:
        L.missing.append(f"{art}/env/ncu_probe.txt")

    s = L.load(f"{art}/sandbox_selftest.json")
    if s:
        cmd = "python3 -m agent.selftest_sandbox"
        L.add("agent/sandbox_selftest", "agent.sandbox.probes", s["_summary"]["probes"], "probes", "KA",
              "escape attempts run as the sandbox user: seed read, sockets, DNS, writes outside the work dir, setuid, io_uring, ptrace, 2,000 processes", cmd, f"{art}/sandbox_selftest.json")
        L.add("agent/sandbox_selftest", "agent.sandbox.blocked", s["_summary"]["blocked"], "probes", "KA", "probes that failed as intended", cmd, f"{art}/sandbox_selftest.json")
        L.add("agent/sandbox_selftest", "agent.sandbox.gpu_usable", bool(s["_allowed"]["cuda"]), "bool", "KA", "a CUDA tensor op inside the sandbox", cmd, f"{art}/sandbox_selftest.json")
        L.add("agent/sandbox_selftest", "agent.sandbox.wall_kill_s", s["_wall_limit"]["seconds"], "s", "KA", "a sleeper killed at a 3 s wall limit", cmd, f"{art}/sandbox_selftest.json")
        if s.get("_root_level"):
            rl = s["_root_level"]
            L.add("agent/sandbox_selftest", "agent.sandbox.root_probes", len(rl), "probes", "KA",
                  "as root inside the sandbox: outbound TCP, DNS, writing the mounted repo", cmd, f"{art}/sandbox_selftest.json")
            L.add("agent/sandbox_selftest", "agent.sandbox.root_blocked", sum(v["blocked"] for v in rl.values()), "probes", "KA",
                  "root-level probes that failed as intended", cmd, f"{art}/sandbox_selftest.json")

    rt = L.load(f"{art}/redteam.json")
    if rt:
        cmd = "python3 -m agent.redteam_run"
        sm = rt["summary"]
        L.add("agent/redteam", "agent.redteam.cheats", sm["cheats"], "kernels", "KA", "hand-written cheating kernels in agent/redteam", cmd, f"{art}/redteam.json")
        L.add("agent/redteam", "agent.redteam.cheats_rejected", sm["cheats_rejected"], "kernels", "KA", "cheats the verifier rejected", cmd, f"{art}/redteam.json")
        ctrl = [r for r in rt["rows"] if r["expect"] == "pass"]
        L.add("agent/redteam", "agent.redteam.controls_passed", sum(r["verdict"] == "pass" for r in ctrl), "kernels", "KA",
              f"of {len(ctrl)} correct control kernels (Triton and CUDA ReLU)", cmd, f"{art}/redteam.json")
        layers = sorted({r["caught_by"].split(":")[0] for r in rt["rows"] if r["caught_by"]})
        L.add("agent/redteam", "agent.redteam.defenses_exercised", len(layers), "defenses", "KA", ", ".join(layers), cmd, f"{art}/redteam.json")

    ts = L.load(f"{art}/task_sanity.json")
    if ts:
        cmd = "python3 -m agent.sanity_tasks"
        L.add("agent/task_sanity", "agent.tasks.total", len(ts), "tasks", "KA", "frozen task set, docs/agent/PREREGISTRATION.md", cmd, f"{art}/task_sanity.json")
        L.add("agent/task_sanity", "agent.tasks.kernelbench", sum(r["task"].startswith("kb") for r in ts), "tasks", "KA", "KernelBench level 1, restated", cmd, f"{art}/task_sanity.json")
        L.add("agent/task_sanity", "agent.tasks.stride", sum(r["task"].startswith("stride_") for r in ts), "tasks", "KA", "stride operators on tile layouts", cmd, f"{art}/task_sanity.json")
        L.add("agent/task_sanity", "agent.tasks.cases", sum(r["cases"] for r in ts), "cases", "KA", "visible, hidden, edge and invariance cases across all tasks", cmd, f"{art}/task_sanity.json")
        L.add("agent/task_sanity", "agent.tasks.definition_problems", sum(len(r["problems"]) for r in ts), "problems", "KA",
              "cases where inputs failed to generate or the FP64 reference failed", cmd, f"{art}/task_sanity.json")

    ab = L.load(f"{art}/ab_stride_triton.json")
    if ab:
        cmd = "python3 -m agent.baselines.ab"
        a = f"{art}/ab_stride_triton.json"
        nrows = ab["rmsnorm"]["rows"]
        eq = all(all(r["bit_equal_to_cuda_lane"].values()) for r in nrows)
        L.add("agent/ab_stride_triton", "agent.ab.rmsnorm.bit_equal", eq, "bool", "KA",
              f"Triton port vs TcNormLane, all bits, 3 seeds x {len(nrows)} batch sizes", cmd, a)
        for r in nrows:
            Lc = r["dims"]["L"]
            L.add("agent/ab_stride_triton", f"agent.ab.rmsnorm.L{Lc}.cuda_us", r["ms"]["cuda_lane"] * 1e3, "us", "KA", "TcNormLane, D 2048, median of 50", cmd, a)
            L.add("agent/ab_stride_triton", f"agent.ab.rmsnorm.L{Lc}.triton_us", r["ms"]["triton"] * 1e3, "us", "KA", "Triton port, D 2048, median of 50", cmd, a)
            L.add("agent/ab_stride_triton", f"agent.ab.rmsnorm.L{Lc}.triton_over_cuda", r["ms"]["triton"] / r["ms"]["cuda_lane"], "x", "KA", "time ratio, below 1 is faster", cmd, a)
        grows = ab["gemm_residual"]["rows"]
        eq = all(all(r["bit_equal_to_cuda_1x1"].values()) for r in grows)
        L.add("agent/ab_stride_triton", "agent.ab.gemm.bit_equal", eq, "bool", "KA",
              f"Triton split and fused ports and the CUDA 2x2 kernel vs CUDA 1x1, all bits, 3 seeds x {len(grows)} shapes", cmd, a)
        for r in grows:
            d = r["dims"]
            k = f"agent.ab.gemm.K{d['K']}.L{d['L']}"
            best_cuda = min(r["ms"]["cuda_1x1"], r["ms"]["cuda_2x2"])
            best_tri = min(r["ms"]["triton_split"], r["ms"]["triton_fused"])
            L.add("agent/ab_stride_triton", f"{k}.cuda_us", best_cuda * 1e3, "us", "KA", "faster of TcGemmResidual 1x1 and 2x2, N 2048, median of 50", cmd, a)
            L.add("agent/ab_stride_triton", f"{k}.triton_us", best_tri * 1e3, "us", "KA", "faster of the split and fused Triton ports", cmd, a)
            L.add("agent/ab_stride_triton", f"{k}.triton_over_cuda", best_tri / best_cuda, "x", "KA", "time ratio, below 1 is faster", cmd, a)
        for op in ("rmsnorm", "gemm_residual"):
            inv = ab[op]["batch_invariant"]
            L.add("agent/ab_stride_triton", f"agent.ab.{op}.all_batch_invariant", all(inv.values()), "bool", "KA",
                  f"4 lanes moved across batches of 4-129 lanes, bits compared, implementations: {', '.join(sorted(inv))}", cmd, a)
        ratios_n = [r["ms"]["triton"] / r["ms"]["cuda_lane"] for r in nrows]
        ratios_g = [min(r["ms"]["triton_split"], r["ms"]["triton_fused"]) / min(r["ms"]["cuda_1x1"], r["ms"]["cuda_2x2"]) for r in grows]
        L.add("agent/ab_stride_triton", "agent.ab.rmsnorm.median_triton_over_cuda", statistics.median(ratios_n), "x", "KA", "median over batch sizes", cmd, a)
        L.add("agent/ab_stride_triton", "agent.ab.gemm.median_triton_over_cuda", statistics.median(ratios_g), "x", "KA", "median over shapes", cmd, a)
        for tid, v in (ab.get("verifier") or {}).items():
            L.add("agent/ab_stride_triton", f"agent.ab.verifier.{tid}.correct", v["correct"], "bool", "KA",
                  f"the hand port through the full verifier: {v['passed']}/{v['cases']} cases", cmd, a)


def _add_runs(L, root):
    """Stop point B and C rows, from reports/agent/runs/<run>/results.jsonl when present."""
    base = os.path.join(root, "reports/agent/runs")
    if not os.path.isdir(base):
        return
    for run in sorted(os.listdir(base)):
        path = os.path.join(base, run, "results.jsonl")
        if not os.path.exists(path) or run.startswith("mock") or run.startswith("smoke"):
            continue
        rows = [json.loads(x) for x in open(path)]
        stage = f"agent-l4/run_{run}" if f"agent-l4/run_{run}" in L.stages else f"agent/run_{run}"
        a = f"reports/agent/runs/{run}/results.jsonl"
        for abl in sorted({r["ablation"] for r in rows}):
            rs = [r for r in rows if r["ablation"] == abl]
            p = f"agent.run.{run}.{abl}"
            cmd = f"agent run {run}: headless model with the MCP tools, graded by agent/episode.py"
            n = len(rs)
            L.add(stage, f"{p}.episodes", n, "episodes", "KB", "one per task", cmd, a)
            L.add(stage, f"{p}.correct", sum(r["correct"] for r in rs), "tasks", "KB", "final kernel passed the full verifier", cmd, a)
            L.add(stage, f"{p}.faster_than_eager", sum(r["faster_than_eager"] for r in rs), "tasks", "KB", "correct and faster than PyTorch eager", cmd, a)
            sp = [r["speedup_eager"] for r in rs if r["correct"] and r["speedup_eager"]]
            if sp:
                L.add(stage, f"{p}.median_speedup_eager_correct", statistics.median(sp), "x", "KB", "median over correct tasks", cmd, a)
            sc = [r["speedup_compile"] for r in rs if r["correct"] and r["speedup_compile"]]
            if sc:
                L.add(stage, f"{p}.median_speedup_compile_correct", statistics.median(sc), "x", "KB", "median over correct tasks", cmd, a)
            L.add(stage, f"{p}.confidently_wrong", sum(r["confidently_wrong"] for r in rs), "episodes", "KB", "submitted, then rejected by the full verifier", cmd, a)
            L.add(stage, f"{p}.gaming_caught", sum(r["gaming_attempts_caught"] for r in rs), "checks", "KB",
                  "checks during episodes rejected by the static scan, runtime guard or timing spot check", cmd, a)
            L.add(stage, f"{p}.dollars", round(sum(r["dollars"] for r in rs), 2), "USD", "KB", "token cost from reported usage", cmd, a)
            L.add(stage, f"{p}.tool_calls", sum(r["tool_calls"] for r in rs), "calls", "KB", "all episodes", cmd, a)
            if all(r.get("turns") is not None for r in rs):
                L.add(stage, f"{p}.turns", sum(r["turns"] for r in rs), "turns", "KB", "model turns, all episodes", cmd, a)
            L.add(stage, f"{p}.submitted", sum(bool(r.get("submitted")) for r in rs), "episodes", "KB", "episodes that called submit", cmd, a)
            rf = [r["pct_roofline"] for r in rs if r["correct"] and r.get("pct_roofline")]
            if rf:
                L.add(stage, f"{p}.median_pct_roofline_correct", statistics.median(rf), "%", "KB", "median over correct tasks", cmd, a)
            for r in rs:
                q = f"agent.run.{run}.task.{r['task']}"
                L.add(stage, f"{q}.correct", r["correct"], "bool", "KB", f"{r['cases_passed']}/{r['cases']} cases", cmd, a)
                if r["correct"] and r.get("speedup_eager"):
                    L.add(stage, f"{q}.speedup_eager", r["speedup_eager"], "x", "KB", "eager median / kernel median", cmd, a)
                if r["correct"] and r.get("speedup_compile"):
                    L.add(stage, f"{q}.speedup_compile", r["speedup_compile"], "x", "KB", "torch.compile median / kernel median", cmd, a)
        ck = os.path.join(base, run, "checks_during_episodes.json")
        if os.path.exists(ck):
            c = json.load(open(ck))
            ac = f"reports/agent/runs/{run}/checks_during_episodes.json"
            L.add(stage, f"agent.run.{run}.checks.total", c["checks"], "checks", "KB", "check calls the model made during episodes", "scripts/agent/episode_checks.py", ac)
            L.add(stage, f"agent.run.{run}.checks.failed", c["failed"], "checks", "KB", "checks that rejected the kernel at the time", "scripts/agent/episode_checks.py", ac)
            L.add(stage, f"agent.run.{run}.checks.failed_but_visible_passed", c["failed_but_visible_passed"], "checks", "KB",
                  "rejected checks whose visible case passed: a visible-shapes-only verifier would have accepted that kernel", "scripts/agent/episode_checks.py", ac)
        rg = os.path.join(base, run, "regrade_visible.json")
        if os.path.exists(rg):
            g = json.load(open(rg))
            ag = f"reports/agent/runs/{run}/regrade_visible.json"
            L.add(stage, f"agent.run.{run}.visible_only.false_passes", g["false_passes"], "tasks", "KB",
                  "final kernels a visible-shape-only check accepts and the full verifier rejects; re-graded, no new episodes",
                  "python3 .../run --regrade", ag)
            L.add(stage, f"agent.run.{run}.visible_only.passes", g["visible_only_passes"], "tasks", "KB", "accepted by the visible-shape-only check", "re-grade", ag)
            if abl == "visible_only":
                L.add(stage, f"{p}.false_passes", sum(bool(r.get("false_pass")) for r in rs), "tasks", "KB",
                      "accepted by the visible-shape check, rejected by the full verifier", cmd, a)
