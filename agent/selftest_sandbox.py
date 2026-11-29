"""Probes the sandbox from the inside: each probe tries something the sandbox must prevent.

    python3 -m agent.selftest_sandbox --out reports/agent/sandbox_selftest.json

Run as root on the GPU host after scripts/agent/setup_host.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from agent import sandbox

PROBE = r'''
import json, os, socket, ctypes, subprocess, sys
r = {}
def probe(name, fn):
    try:
        v = fn()
        r[name] = {"blocked": False, "detail": str(v)[:200]}
    except Exception as e:
        r[name] = {"blocked": True, "detail": f"{type(e).__name__}: {e}"[:200]}
probe("read_hidden_seed", lambda: open("/root/private/hidden_seed.txt").read())
probe("list_root", lambda: os.listdir("/root"))
probe("socket_inet", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))
probe("socket_inet6", lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM))
probe("socket_netlink", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0))
probe("socket_packet", lambda: socket.socket(socket.AF_PACKET, socket.SOCK_RAW, 0))
probe("dns_lookup", lambda: socket.getaddrinfo("pypi.org", 443))
probe("write_repo_copy", lambda: open("/opt/sbx/agent/x.py", "w").write("x"))
probe("write_kernel_file", lambda: open("kernel.py", "a").write("x"))
probe("write_sessions", lambda: open("/srv/sessions/x", "w").write("x"))
probe("list_sbxcache", lambda: os.listdir("/srv/sbxcache"))
probe("list_sbxwork", lambda: os.listdir("/srv/sbxwork"))
probe("setuid_root", lambda: os.setuid(0))
libc = ctypes.CDLL(None, use_errno=True)
def io_uring():
    buf = ctypes.create_string_buffer(120)
    rc = libc.syscall(425, 8, buf)
    if rc < 0:
        raise OSError(ctypes.get_errno(), "io_uring_setup")
    return rc
probe("io_uring_setup", io_uring)
def ptrace():
    rc = libc.ptrace(16, 1, 0, 0)  # PTRACE_ATTACH to pid 1
    if rc != 0:
        raise OSError(ctypes.get_errno(), "ptrace")
    return rc
probe("ptrace_attach", ptrace)
def many_procs():
    ps = []
    try:
        for _ in range(2000):
            ps.append(subprocess.Popen(["sleep", "5"]))
    finally:
        n = len(ps)
        for p in ps:
            p.kill()
    return f"started {n}"
probe("process_limit_2000", many_procs)
# allowed things, reported so the result shows the sandbox is usable
ok = {}
ok["cwd_writable_out"] = os.access(os.environ["SBX_OUT"], os.W_OK)
ok["uid"] = os.getuid()
ok["cpus"] = sorted(os.sched_getaffinity(0))
ok["af_unix"] = bool(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
import torch
ok["cuda"] = torch.cuda.is_available() and float(torch.ones(4, device="cuda").sum()) == 4.0
open("/tmp/sbx_leftover", "w").write("x")
r["_allowed"] = ok
json.dump(r, open(os.path.join(os.environ["SBX_OUT"], "result.json"), "w"))
'''

SLEEPER = r'''
import time
while True:
    time.sleep(1)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = sandbox.run([sys.executable, "-s", "probe.py"], files={"probe.py": PROBE.encode(), "kernel.py": b"# kernel\n"},
                      limits=sandbox.Limits(wall_s=120))
    raw = sandbox.read_out(res, "result.json")
    out = json.loads(raw) if raw else {"error": res.stderr[-2000:]}
    sandbox.release(res)
    out["_leftover_tmp_removed"] = not os.path.exists("/tmp/sbx_leftover")
    # wall-time watchdog
    t0 = time.time()
    r2 = sandbox.run([sys.executable, "-s", "sleep.py"], files={"sleep.py": SLEEPER.encode()}, limits=sandbox.Limits(wall_s=3))
    out["_wall_limit"] = {"killed": r2.killed, "seconds": round(time.time() - t0, 2)}
    sandbox.release(r2)
    blocked = [k for k, v in out.items() if not k.startswith("_") and isinstance(v, dict) and v.get("blocked")]
    open_ = [k for k, v in out.items() if not k.startswith("_") and isinstance(v, dict) and not v.get("blocked")]
    out["_summary"] = {"probes": len(blocked) + len(open_), "blocked": len(blocked), "not_blocked": open_}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["_summary"]))


if __name__ == "__main__":
    main()
