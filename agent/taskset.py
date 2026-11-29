"""The 15-task set for the agent runs, chosen by a fixed rule from the 33 tasks in agent/tasks.py.

Rule: group the 30 KernelBench tasks by their KernelBench level 1 section, and in each of the six
groups take the 2 tasks whose SHA-256(task id) is smallest; add the 3 stride operators. The rule uses
nothing about how hard a task is or how a model might do on it, and it is fixed in this file before
any agent episode.
"""
from __future__ import annotations

import hashlib

from agent.tasks import BY_ID, TASKS

GROUPS = {
    "matmul": ["kb1_square_matmul", "kb2_matmul", "kb3_bmm", "kb4_matvec", "kb6_matmul_large_k", "kb7_matmul_small_k",
               "kb8_matmul_irregular", "kb16_matmul_transposed_a", "kb17_matmul_transposed_b"],
    "activation": ["kb19_relu", "kb21_sigmoid", "kb23_softmax", "kb24_log_softmax", "kb25_swish", "kb26_gelu", "kb88_gelu_tanh"],
    "normalization": ["kb36_rmsnorm", "kb37_frobenius_norm", "kb38_l1_norm", "kb39_l2_norm", "kb40_layernorm"],
    "pooling": ["kb41_maxpool1d", "kb42_maxpool2d", "kb44_avgpool1d"],
    "reduction": ["kb47_sum_dim1", "kb48_mean_dim1", "kb49_max_dim1", "kb51_argmax_dim1"],
    "scan_loss": ["kb89_cumsum", "kb95_cross_entropy"],
}
PER_GROUP = 2
STRIDE = ["stride_rmsnorm", "stride_gemm_residual", "stride_decode_attention"]


def _h(task_id: str) -> str:
    return hashlib.sha256(task_id.encode()).hexdigest()


def select() -> list[str]:
    kb = [t.id for t in TASKS if t.id.startswith("kb")]
    grouped = sorted(x for g in GROUPS.values() for x in g)
    assert grouped == sorted(kb), "every KernelBench task must be in exactly one group"
    picked = []
    for g in GROUPS.values():
        picked += sorted(g, key=_h)[:PER_GROUP]
    return STRIDE + sorted(picked, key=lambda t: list(BY_ID).index(t))


TASKSET = select()

if __name__ == "__main__":
    for t in TASKSET:
        print(t, _h(t)[:12])
