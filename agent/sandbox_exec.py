"""Exec wrapper for untrusted kernel code. Runs as root, drops to the sandbox user, then execs.

Usage: python3 -I sandbox_exec.py '<json config>' -- argv...

Order matters: rlimits and CPU affinity first, then groups/gid/uid, then no_new_privs and the
seccomp filter, then exec. After exec the process cannot regain root, open an AF_INET/AF_INET6/
AF_PACKET/AF_NETLINK socket, set up io_uring (which can create sockets without socket()), ptrace,
or read another process's memory.
"""
import ctypes
import json
import os
import resource
import struct
import sys

# x86_64 syscall numbers
NR = {"socket": 41, "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "perf_event_open": 298,
      "bpf": 321, "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427, "unshare": 272,
      "setns": 308, "mount": 165, "kexec_load": 246, "init_module": 175, "finit_module": 313, "keyctl": 250,
      "add_key": 248, "request_key": 249, "userfaultfd": 323}
AUDIT_ARCH_X86_64 = 0xC000003E
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_KILL_PROCESS = 0x80000000
EACCES, EPERM = 13, 1
AF_UNIX = 1

# BPF opcodes
LD_W_ABS = 0x20
JEQ_K = 0x15
JGE_K = 0x35
RET_K = 0x06


def _ins(code, jt, jf, k):
    return struct.pack("HBBI", code, jt, jf, k)


def build_filter(allow_inet=False):
    """allow_inet: profile runs only. Nsight Compute's front end and its target talk over 127.0.0.1;
    the sandbox service still blocks every connection that would leave the sandbox."""
    deny = [NR[k] for k in NR if k != "socket"]
    prog = []
    prog.append(_ins(LD_W_ABS, 0, 0, 4))  # arch
    prog.append(_ins(JEQ_K, 1, 0, AUDIT_ARCH_X86_64))
    prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS))
    prog.append(_ins(LD_W_ABS, 0, 0, 0))  # syscall number
    prog.append(_ins(JGE_K, 0, 1, 0x40000000))  # x32 ABI: refuse
    prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ERRNO | EPERM))
    for nr in deny:
        prog.append(_ins(JEQ_K, 0, 1, nr))
        prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ERRNO | EPERM))
    if allow_inet:
        prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ALLOW))
        return b"".join(prog), len(prog)
    prog.append(_ins(JEQ_K, 1, 0, NR["socket"]))
    prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ALLOW))
    prog.append(_ins(LD_W_ABS, 0, 0, 16))  # args[0] low word: the address family
    prog.append(_ins(JEQ_K, 0, 1, AF_UNIX))
    prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ALLOW))
    prog.append(_ins(RET_K, 0, 0, SECCOMP_RET_ERRNO | EACCES))
    return b"".join(prog), len(prog)


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def install_seccomp(allow_inet=False):
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    code, n = build_filter(allow_inet)
    buf = ctypes.create_string_buffer(code, len(code))
    prog = SockFprog(n, ctypes.cast(buf, ctypes.c_void_p))
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP")


def main():
    cfg = json.loads(sys.argv[1])
    sep = sys.argv.index("--")
    argv = sys.argv[sep + 1:]
    os.setsid()
    os.chdir(cfg["cwd"])
    lim = cfg["limits"]
    resource.setrlimit(resource.RLIMIT_CPU, (lim["cpu_s"], lim["cpu_s"]))
    resource.setrlimit(resource.RLIMIT_NOFILE, (lim["nofile"], lim["nofile"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (lim["fsize"], lim["fsize"]))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if cfg.get("cpus"):
        os.sched_setaffinity(0, cfg["cpus"])
    if os.getuid() == 0:
        os.setgroups([])
        os.setgid(cfg["gid"])
        os.setuid(cfg["uid"])
        # per-user process cap only binds once we are that user
        resource.setrlimit(resource.RLIMIT_NPROC, (lim["nproc"], lim["nproc"]))
    install_seccomp(bool(cfg.get("allow_inet")))
    os.umask(0o077)
    os.execvpe(argv[0], argv, cfg["env"])


if __name__ == "__main__":
    main()
