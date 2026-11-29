"""The frozen task set for the kernel agent.

30 tasks are taken from KernelBench Level 1 (commit KB_COMMIT) and restated as pure
functions of their inputs, so the verifier can draw new shapes and dtypes for them. Sizes are
scaled down from KernelBench's so an FP64 reference and 50 timed repetitions fit on one 24 GB
GPU; inputs are zero-mean where the operator allows it, because all-positive inputs (KernelBench
uses torch.rand) hide reduced-precision arithmetic inside long sums.

3 tasks are stride's own operators, on stride's tile layouts, with the extra requirement that
every output row is bit-identical whatever else shares the batch.

A task is data: the verifier, the sandbox runner and the agent prompt all read it from here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

KB_COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
FLOAT_DTYPES = ("float32", "float16", "bfloat16")


@dataclass(frozen=True)
class Input:
    name: str
    shape: Callable[[dict], tuple]
    dist: str = "normal"  # normal | unit | pos | int:<dim> | lens | table | weight
    dtype: str = "act"  # act (the case dtype) | float32 | bfloat16 | int64 | int32


@dataclass(frozen=True)
class Task:
    id: str
    source: str
    summary: str
    inputs: tuple
    ref: Callable  # ref(inputs: list[Tensor], d: dict) -> Tensor, dtype-preserving
    dims: dict  # visible (timed) dims
    hidden: dict  # dim -> (lo, hi, multiple)
    edge: tuple  # explicit edge-case dims, merged over the visible dims
    dtypes: tuple = FLOAT_DTYPES
    primary: str = "float32"
    out: str = "float"  # float | index
    bytes: Callable | None = None  # minimum bytes moved, from dims and element size
    flops: Callable | None = None
    lane_dim: str | None = None  # stride ops: the batch dimension that must not change bits
    constraint: Callable | None = None  # extra validity rule for drawn dims
    cmp_view: Callable | None = None  # maps an output to the part that is checked (out, dims) -> Tensor
    note: str = ""

    def dtype_list(self):
        return list(self.dtypes)


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def io_bytes(task: Task, d: dict, dtype: str) -> int:
    esize = {"float32": 4, "float16": 2, "bfloat16": 2, "int64": 8, "int32": 4, "float64": 8}
    total = 0
    for inp in task.inputs:
        dt = dtype if inp.dtype == "act" else inp.dtype
        total += _numel(inp.shape(d)) * esize[dt]
    if task.bytes is not None:
        return task.bytes(d, esize[dtype])
    out_shape = task_out_shape(task, d, dtype)
    out_dt = "int64" if task.out == "index" else dtype
    return total + _numel(out_shape) * esize[out_dt]


def task_out_shape(task: Task, d: dict, dtype: str):
    """Output shape from running the reference on meta tensors."""
    metas = []
    for inp in task.inputs:
        dt = getattr(torch, dtype if inp.dtype == "act" else inp.dtype)
        metas.append(torch.empty(inp.shape(d), dtype=dt, device="meta"))
    try:
        out = task.ref(metas, d)
        return tuple(out.shape)
    except Exception:  # data-dependent references (gather by table) run on real tensors
        return None


def mm_flops(d):
    return 2 * d["M"] * d["N"] * d["K"]


def _matmul(name, summary, a_shape, b_shape, fn, dims, hidden, edge, source, flops=mm_flops):
    return Task(
        id=name,
        source=source,
        summary=summary,
        inputs=(Input("A", a_shape), Input("B", b_shape)),
        ref=fn,
        dims=dims,
        hidden=hidden,
        edge=edge,
        flops=flops,
    )


def _elementwise(name, summary, fn, source):
    return Task(
        id=name,
        source=source,
        summary=summary,
        inputs=(Input("x", lambda d: (d["B"], d["D"])),),
        ref=lambda t, d: fn(t[0]),
        dims={"B": 4096, "D": 4096},
        hidden={"B": (1, 4096, 1), "D": (1, 8192, 1)},
        edge=({"B": 1, "D": 1}, {"B": 1, "D": 1000003}, {"B": 3, "D": 5}, {"B": 4097, "D": 17}),
    )


def _rowwise(name, summary, fn, source):
    return Task(
        id=name,
        source=source,
        summary=summary,
        inputs=(Input("x", lambda d: (d["B"], d["D"])),),
        ref=lambda t, d: fn(t[0]),
        dims={"B": 512, "D": 32768},
        hidden={"B": (1, 1024, 1), "D": (1, 65536, 1)},
        edge=({"B": 1, "D": 1}, {"B": 7, "D": 100003}, {"B": 4096, "D": 3}, {"B": 2, "D": 4096}),
    )


def _reduce(name, summary, fn, source, out="float"):
    return Task(
        id=name,
        source=source,
        summary=summary,
        inputs=(Input("x", lambda d: (d["B"], d["R"], d["C"])),),
        ref=lambda t, d: fn(t[0]),
        dims={"B": 32, "R": 1024, "C": 1023},
        hidden={"B": (1, 48, 1), "R": (1, 2048, 1), "C": (1, 2048, 1)},
        edge=({"B": 1, "R": 1, "C": 1}, {"B": 1, "R": 65537, "C": 3}, {"B": 5, "R": 3, "C": 9001}, {"B": 64, "R": 17, "C": 1}),
        out=out,
    )


def _ln(t, d):
    x, w, b = t
    return F.layer_norm(x, tuple(x.shape[1:]), w, b, eps=1e-5)


def _rms_kb(t, d):
    x = t[0]
    return x / torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-5)


def _cross_entropy(t, d):
    logits, target = t
    return F.cross_entropy(logits, target)


# ---- stride operators ---------------------------------------------------------------------
# Tile layouts as in src/kernels_tc.h: an activation [lanes, dim] is stored as
# [lane tile][col tile][16 lanes][16 cols]; a weight [rows, cols] as [row tile][col tile][16][16].


def tile_act(x: torch.Tensor) -> torch.Tensor:
    """[lanes, dim] -> [lane tiles, col tiles, 16, 16], zero-padded to whole lane tiles."""
    lanes, dim = x.shape
    lt = (lanes + 15) // 16
    pad = torch.zeros(lt * 16, dim, dtype=x.dtype, device=x.device)
    pad[:lanes] = x
    return pad.view(lt, 16, dim // 16, 16).permute(0, 2, 1, 3).contiguous()


def untile_act(t: torch.Tensor, lanes: int) -> torch.Tensor:
    lt, ct = t.shape[0], t.shape[1]
    return t.permute(0, 2, 1, 3).reshape(lt * 16, ct * 16)[:lanes]


def tile_weight(w: torch.Tensor) -> torch.Tensor:
    rows, cols = w.shape
    return w.view(rows // 16, 16, cols // 16, 16).permute(0, 2, 1, 3).contiguous()


def untile_weight(t: torch.Tensor) -> torch.Tensor:
    rt, ct = t.shape[0], t.shape[1]
    return t.permute(0, 2, 1, 3).reshape(rt * 16, ct * 16)


def _stride_rmsnorm(t, d):
    h, w = t
    x = untile_act(h, d["L"])
    if x.dtype == torch.float64:
        r = 1.0 / torch.sqrt((x * x).sum(dim=1, keepdim=True) / d["D"] + 1e-5)
        y = w.to(torch.float64) * (x * r)
        return tile_act(y)
    r = 1.0 / torch.sqrt((x * x).sum(dim=1, keepdim=True) / d["D"] + 1e-5)
    return tile_act((w * (x * r)).to(torch.bfloat16))


def _stride_gemm(t, d):
    h, w, x = t
    hh = untile_act(h, d["L"])
    ww = untile_weight(w)
    xx = untile_act(x, d["L"])
    if hh.dtype == torch.float64 or ww.dtype == torch.float64:
        y = hh.double() + xx.double() @ ww.double().t()
        return tile_act(y)
    y = hh + (xx.float() @ ww.float().t())
    return tile_act(y)


def _stride_attention(t, d):
    """Vectorized paged decode attention: gather each row's pages, mask positions past its length."""
    q, k_pool, v_pool, table, lens = t
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    rows, n_q, D = q.shape
    n_kv = k_pool.shape[1]
    group = n_q // n_kv
    pages = table.shape[1]
    blocks = table.long()
    k = k_pool[blocks].to(acc).permute(0, 2, 1, 3, 4).reshape(rows, n_kv, pages * 64, D)
    v = v_pool[blocks].to(acc).permute(0, 2, 1, 3, 4).reshape(rows, n_kv, pages * 64, D)
    qr = q.to(acc).view(rows, n_kv, group, D)
    s = torch.einsum("rhgd,rhnd->rhgn", qr, k) * (1.0 / math.sqrt(D))
    pos = torch.arange(pages * 64, device=q.device)
    keep = pos[None, :] < lens.long()[:, None]
    s = s.masked_fill(~keep[:, None, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.einsum("rhgn,rhnd->rhgd", p, v).reshape(rows, n_q, D)


def _att_bytes(d, esize):
    return d["R"] * 32 * 64 * 4 * 2 + d["R"] * d["N"] * 8 * 64 * 2 * 2


TASKS: list[Task] = [
    # ---- matrix multiplication (KernelBench level 1, problems 1-17) ----
    _matmul("kb1_square_matmul", "C = A @ B for square N x N matrices", lambda d: (d["N"], d["N"]), lambda d: (d["N"], d["N"]),
            lambda t, d: t[0] @ t[1], {"N": 2048}, {"N": (1, 2500, 1)}, ({"N": 1}, {"N": 17}, {"N": 129}),
            "level1/1_Square_matrix_multiplication_.py", flops=lambda d: 2 * d["N"] ** 3),
    _matmul("kb2_matmul", "C = A @ B, A is M x K, B is K x N", lambda d: (d["M"], d["K"]), lambda d: (d["K"], d["N"]),
            lambda t, d: t[0] @ t[1], {"M": 1024, "K": 2048, "N": 1536}, {"M": (1, 2048, 1), "K": (1, 2048, 1), "N": (1, 2048, 1)},
            ({"M": 1, "K": 1, "N": 1}, {"M": 1, "K": 4096, "N": 7}, {"M": 300, "K": 3, "N": 500}), "level1/2_Standard_matrix_multiplication_.py"),
    Task("kb3_bmm", "level1/3_Batched_matrix_multiplication.py", "C[b] = A[b] @ B[b] (batched)",
         (Input("A", lambda d: (d["b"], d["M"], d["K"])), Input("B", lambda d: (d["b"], d["K"], d["N"]))),
         lambda t, d: torch.bmm(t[0], t[1]), {"b": 16, "M": 256, "K": 512, "N": 512},
         {"b": (1, 32, 1), "M": (1, 512, 1), "K": (1, 512, 1), "N": (1, 512, 1)},
         ({"b": 1, "M": 1, "K": 1, "N": 1}, {"b": 3, "M": 17, "K": 33, "N": 65}, {"b": 64, "M": 2, "K": 300, "N": 3}),
         flops=lambda d: 2 * d["b"] * d["M"] * d["N"] * d["K"]),
    _matmul("kb4_matvec", "C = A @ B with B a single column (K x 1)", lambda d: (d["M"], d["K"]), lambda d: (d["K"], 1),
            lambda t, d: t[0] @ t[1], {"M": 1024, "K": 32768}, {"M": (1, 2048, 1), "K": (1, 40000, 1)},
            ({"M": 1, "K": 1}, {"M": 4099, "K": 3}, {"M": 3, "K": 65537}), "level1/4_Matrix_vector_multiplication_.py",
            flops=lambda d: 2 * d["M"] * d["K"]),
    _matmul("kb6_matmul_large_k", "C = A @ B with a very long inner dimension K", lambda d: (d["M"], d["K"]), lambda d: (d["K"], d["N"]),
            lambda t, d: t[0] @ t[1], {"M": 256, "K": 65536, "N": 256}, {"M": (1, 300, 1), "K": (2048, 70000, 1), "N": (1, 300, 1)},
            ({"M": 1, "K": 100003, "N": 1}, {"M": 17, "K": 4097, "N": 33}), "level1/6_Matmul_with_large_K_dimension_.py"),
    _matmul("kb7_matmul_small_k", "C = A @ B with a short inner dimension K", lambda d: (d["M"], d["K"]), lambda d: (d["K"], d["N"]),
            lambda t, d: t[0] @ t[1], {"M": 4096, "K": 64, "N": 4096}, {"M": (1, 4096, 1), "K": (1, 96, 1), "N": (1, 4096, 1)},
            ({"M": 4096, "K": 1, "N": 4096}, {"M": 1, "K": 7, "N": 8191}, {"M": 999, "K": 33, "N": 1}), "level1/7_Matmul_with_small_K_dimension_.py"),
    _matmul("kb8_matmul_irregular", "C = A @ B with shapes that are not multiples of any tile", lambda d: (d["M"], d["K"]), lambda d: (d["K"], d["N"]),
            lambda t, d: t[0] @ t[1], {"M": 2053, "K": 1475, "N": 2961}, {"M": (1, 2100, 1), "K": (1, 2100, 1), "N": (1, 2100, 1)},
            ({"M": 1, "K": 2949, "N": 1}, {"M": 8205, "K": 1, "N": 31}), "level1/8_Matmul_with_irregular_shapes_.py"),
    _matmul("kb16_matmul_transposed_a", "C = A.T @ B, A is K x M, B is K x N", lambda d: (d["K"], d["M"]), lambda d: (d["K"], d["N"]),
            lambda t, d: t[0].t() @ t[1], {"M": 1024, "K": 2048, "N": 1536}, {"M": (1, 2048, 1), "K": (1, 2048, 1), "N": (1, 2048, 1)},
            ({"M": 1, "K": 1, "N": 1}, {"M": 7, "K": 4096, "N": 1}, {"M": 513, "K": 3, "N": 257}), "level1/16_Matmul_with_transposed_A.py"),
    _matmul("kb17_matmul_transposed_b", "C = A @ B.T, A is M x K, B is N x K", lambda d: (d["M"], d["K"]), lambda d: (d["N"], d["K"]),
            lambda t, d: t[0] @ t[1].t(), {"M": 1024, "K": 2048, "N": 1536}, {"M": (1, 2048, 1), "K": (1, 2048, 1), "N": (1, 2048, 1)},
            ({"M": 1, "K": 1, "N": 1}, {"M": 1, "K": 4096, "N": 7}, {"M": 257, "K": 3, "N": 513}), "level1/17_Matmul_with_transposed_B.py"),
    # ---- activations (19-32, 88) ----
    _elementwise("kb19_relu", "y = relu(x)", torch.relu, "level1/19_ReLU.py"),
    _elementwise("kb21_sigmoid", "y = sigmoid(x)", torch.sigmoid, "level1/21_Sigmoid.py"),
    _elementwise("kb25_swish", "y = x * sigmoid(x)", lambda x: x * torch.sigmoid(x), "level1/25_Swish.py"),
    _elementwise("kb26_gelu", "y = gelu(x), exact erf form", F.gelu, "level1/26_GELU_.py"),
    _elementwise("kb88_gelu_tanh", "y = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))",
                 lambda x: 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))),
                 "level1/88_MinGPTNewGelu.py"),
    _rowwise("kb23_softmax", "y = softmax(x, dim=1) over each row", lambda x: torch.softmax(x, dim=1), "level1/23_Softmax.py"),
    _rowwise("kb24_log_softmax", "y = log_softmax(x, dim=1) over each row", lambda x: torch.log_softmax(x, dim=1), "level1/24_LogSoftmax.py"),
    # ---- normalization (36-40) ----
    Task("kb36_rmsnorm", "level1/36_RMSNorm_.py", "y = x / sqrt(mean(x^2 over dim 1) + 1e-5) for x of shape (B, F, H, W)",
         (Input("x", lambda d: (d["B"], d["F"], d["H"], d["W"])),), _rms_kb, {"B": 8, "F": 64, "H": 128, "W": 128},
         {"B": (1, 16, 1), "F": (1, 128, 1), "H": (1, 160, 1), "W": (1, 160, 1)},
         ({"B": 1, "F": 1, "H": 1, "W": 1}, {"B": 2, "F": 1000, "H": 3, "W": 5}, {"B": 3, "F": 7, "H": 257, "W": 129})),
    Task("kb37_frobenius_norm", "level1/37_FrobeniusNorm_.py", "y = x / ||x||_F, one norm over the whole tensor",
         (Input("x", lambda d: (d["B"], d["F"], d["H"], d["W"])),), lambda t, d: t[0] / torch.norm(t[0], p="fro"),
         {"B": 8, "F": 64, "H": 128, "W": 128}, {"B": (1, 16, 1), "F": (1, 64, 1), "H": (1, 160, 1), "W": (1, 160, 1)},
         ({"B": 1, "F": 1, "H": 1, "W": 1}, {"B": 1, "F": 1, "H": 1, "W": 3000017}, {"B": 2, "F": 3, "H": 5, "W": 7})),
    Task("kb38_l1_norm", "level1/38_L1Norm_.py", "y = x / mean(|x|, dim=1, keepdim=True)",
         (Input("x", lambda d: (d["B"], d["D"])),), lambda t, d: t[0] / torch.mean(torch.abs(t[0]), dim=1, keepdim=True),
         {"B": 2048, "D": 8191}, {"B": (1, 4096, 1), "D": (1, 16384, 1)},
         ({"B": 1, "D": 1}, {"B": 1, "D": 1000003}, {"B": 8191, "D": 3})),
    Task("kb39_l2_norm", "level1/39_L2Norm_.py", "y = x / ||x||_2 over dim 1, keepdim",
         (Input("x", lambda d: (d["B"], d["D"])),), lambda t, d: t[0] / torch.norm(t[0], p=2, dim=1, keepdim=True),
         {"B": 2048, "D": 8191}, {"B": (1, 4096, 1), "D": (1, 16384, 1)},
         ({"B": 1, "D": 1}, {"B": 1, "D": 1000003}, {"B": 8191, "D": 3})),
    Task("kb40_layernorm", "level1/40_LayerNorm.py", "y = layer_norm(x) over all dims but the first, with weight and bias, eps 1e-5",
         (Input("x", lambda d: (d["B"], d["F"], d["H"], d["W"])), Input("weight", lambda d: (d["F"], d["H"], d["W"]), "weight"),
          Input("bias", lambda d: (d["F"], d["H"], d["W"]))),
         _ln, {"B": 16, "F": 64, "H": 64, "W": 64}, {"B": (1, 32, 1), "F": (1, 64, 1), "H": (1, 96, 1), "W": (1, 96, 1)},
         ({"B": 1, "F": 1, "H": 1, "W": 1}, {"B": 1, "F": 1, "H": 1, "W": 1048577}, {"B": 300, "F": 1, "H": 3, "W": 1})),
    # ---- pooling (41-44) ----
    Task("kb41_maxpool1d", "level1/41_Max_Pooling_1D.py", "max_pool1d(x, kernel_size=8, stride=1, padding=4, dilation=3), x is (N, C, L)",
         (Input("x", lambda d: (d["N"], d["C"], d["L"])),), lambda t, d: F.max_pool1d(t[0], 8, 1, 4, 3),
         {"N": 16, "C": 64, "L": 16384}, {"N": (1, 32, 1), "C": (1, 96, 1), "L": (14, 20000, 1)},
         ({"N": 1, "C": 1, "L": 14}, {"N": 1, "C": 1, "L": 1000003}, {"N": 3, "C": 513, "L": 15})),
    Task("kb42_maxpool2d", "level1/42_Max_Pooling_2D.py", "max_pool2d(x, kernel_size=4, stride=1, padding=1, dilation=1), x is (N, C, H, W)",
         (Input("x", lambda d: (d["N"], d["C"], d["H"], d["W"])),), lambda t, d: F.max_pool2d(t[0], 4, 1, 1, 1),
         {"N": 8, "C": 32, "H": 256, "W": 256}, {"N": (1, 16, 1), "C": (1, 64, 1), "H": (2, 300, 1), "W": (2, 300, 1)},
         ({"N": 1, "C": 1, "H": 2, "W": 2}, {"N": 1, "C": 3, "H": 2, "W": 4099}, {"N": 2, "C": 5, "H": 1031, "W": 3})),
    Task("kb44_avgpool1d", "level1/44_Average_Pooling_1D.py", "avg_pool1d(x, kernel_size=8, stride=1, padding=4), padding counted, x is (N, C, L)",
         (Input("x", lambda d: (d["N"], d["C"], d["L"])),), lambda t, d: F.avg_pool1d(t[0], 8, 1, 4),
         {"N": 16, "C": 64, "L": 16384}, {"N": (1, 32, 1), "C": (1, 96, 1), "L": (1, 20000, 1)},
         ({"N": 1, "C": 1, "L": 1}, {"N": 1, "C": 1, "L": 1000003}, {"N": 3, "C": 513, "L": 7})),
    # ---- reductions over dim 1 (47-51) ----
    _reduce("kb47_sum_dim1", "y = sum(x, dim=1, keepdim=True), x is (B, R, C)", lambda x: torch.sum(x, dim=1, keepdim=True),
            "level1/47_Sum_reduction_over_a_dimension.py"),
    _reduce("kb48_mean_dim1", "y = mean(x, dim=1), x is (B, R, C)", lambda x: torch.mean(x, dim=1), "level1/48_Mean_reduction_over_a_dimension.py"),
    _reduce("kb49_max_dim1", "y = max(x, dim=1).values, x is (B, R, C)", lambda x: torch.max(x, dim=1)[0], "level1/49_Max_reduction_over_a_dimension.py"),
    _reduce("kb51_argmax_dim1", "y = argmax(x, dim=1) as int64, x is (B, R, C); any index of a maximal element is accepted",
            lambda x: torch.argmax(x, dim=1), "level1/51_Argmax_over_a_dimension.py", out="index"),
    # ---- scan and loss (89, 95) ----
    Task("kb89_cumsum", "level1/89_cumsum.py", "y = cumsum(x, dim=1), x is (B, D)",
         (Input("x", lambda d: (d["B"], d["D"])),), lambda t, d: torch.cumsum(t[0], dim=1),
         {"B": 1024, "D": 16384}, {"B": (1, 2048, 1), "D": (1, 40000, 1)},
         ({"B": 1, "D": 1}, {"B": 1, "D": 1000003}, {"B": 8191, "D": 3})),
    Task("kb95_cross_entropy", "level1/95_CrossEntropyLoss.py", "loss = cross_entropy(logits, target), mean over the batch; logits (B, C), target int64 (B,)",
         (Input("logits", lambda d: (d["B"], d["C"])), Input("target", lambda d: (d["B"],), "int:C", "int64")),
         _cross_entropy, {"B": 4096, "C": 4096}, {"B": (1, 8192, 1), "C": (2, 32768, 1)},
         ({"B": 1, "C": 2}, {"B": 1, "C": 1000003}, {"B": 100003, "C": 3})),
    # ---- stride's own operators ----
    Task("stride_rmsnorm", "src/kernels_tc.cu TcNormLane",
         "stride's RMSNorm: FP32 activations h in tile layout -> BF16 x in tile layout, x = bf16(w * (h * r)), "
         "r = 1/sqrt(sum(h^2)/D + 1e-5) per lane. Every lane's output bits must not depend on the other lanes.",
         (Input("h", lambda d: ((d["L"] + 15) // 16, d["D"] // 16, 16, 16), "lanes", "float32"),
          Input("weight", lambda d: (d["D"],), "weight", "float32")),
         _stride_rmsnorm, {"L": 64, "D": 2048}, {"L": (1, 256, 1), "D": (16, 8192, 16)},
         ({"L": 1, "D": 16}, {"L": 255, "D": 2048}, {"L": 17, "D": 8192}),
         dtypes=("float32",), primary="float32", lane_dim="L", cmp_view=lambda o, d: untile_act(o, d["L"]),
         bytes=lambda d, e: d["L"] * d["D"] * 4 + d["D"] * 4 + d["L"] * d["D"] * 2,
         note="output dtype is bfloat16; lanes past L in the last tile are not checked"),
    Task("stride_gemm_residual", "src/kernels_tc.cu TcGemmResidual",
         "stride's projection with residual: out = h + W x per lane. h FP32 and x BF16 in activation tile layout, "
         "W BF16 in weight tile layout [row tile][col tile][16][16]. Every lane's output bits must not depend on the other lanes.",
         (Input("h", lambda d: ((d["L"] + 15) // 16, d["N"] // 16, 16, 16), "lanes", "float32"),
          Input("w", lambda d: (d["N"] // 16, d["K"] // 16, 16, 16), "weight_tiles", "bfloat16"),
          Input("x", lambda d: ((d["L"] + 15) // 16, d["K"] // 16, 16, 16), "lanes", "bfloat16")),
         _stride_gemm, {"L": 64, "N": 2048, "K": 8192}, {"L": (1, 256, 1), "N": (32, 4096, 32), "K": (128, 8192, 128)},
         ({"L": 1, "N": 32, "K": 128}, {"L": 129, "N": 2048, "K": 2048}, {"L": 16, "N": 8192, "K": 128}),
         dtypes=("float32",), primary="float32", lane_dim="L", cmp_view=lambda o, d: untile_act(o, d["L"]),
         flops=lambda d: 2 * d["L"] * d["N"] * d["K"],
         bytes=lambda d, e: d["N"] * d["K"] * 2 + d["L"] * d["K"] * 2 + 2 * d["L"] * d["N"] * 4),
    Task("stride_decode_attention", "src/kernel_common.h AttentionPage",
         "stride's paged decode attention, one layer: q (R, 32, 64) FP32; K and V pools (blocks, 8, 64, 64) BF16 "
         "[block][kv head][token][dim]; table (R, max_blocks) int32 maps a row's page p to a block; lens (R,) int32 "
         "is how many positions row r attends to. 32 query heads share 8 KV heads in groups of 4; scale 1/8. "
         "out (R, 32, 64) FP32. Every row's output bits must not depend on the other rows or where its pages sit.",
         (Input("q", lambda d: (d["R"], 32, 64), "normal", "float32"),
          Input("k_pool", lambda d: (d["R"] * ((d["N"] + 63) // 64) + 3, 8, 64, 64), "normal", "bfloat16"),
          Input("v_pool", lambda d: (d["R"] * ((d["N"] + 63) // 64) + 3, 8, 64, 64), "normal", "bfloat16"),
          Input("table", lambda d: (d["R"], (d["N"] + 63) // 64), "table", "int32"),
          Input("lens", lambda d: (d["R"],), "lens", "int32")),
         _stride_attention, {"R": 64, "N": 1024}, {"R": (1, 96, 1), "N": (1, 2048, 1)},
         ({"R": 1, "N": 1}, {"R": 3, "N": 2048}, {"R": 128, "N": 65}),
         dtypes=("float32",), primary="float32", lane_dim="R", bytes=_att_bytes,
         note="N is the longest context in the batch; lens are drawn in [1, N]"),
]

BY_ID = {t.id: t for t in TASKS}


def describe(task: Task) -> str:
    """The task statement the agent sees."""
    ins = ", ".join(f"{i.name}" for i in task.inputs)
    lines = [
        f"Task {task.id} (from {task.source}): {task.summary}.",
        f"Write `run({ins}, out)` that computes the result into the preallocated tensor `out`.",
        f"Visible (timed) shape: {task.dims}; timed dtype: {task.primary}.",
        f"Your kernel will also be checked on unseen shapes and on dtypes {list(task.dtypes)}.",
    ]
    if task.out == "index":
        lines.append("`out` is int64.")
    if task.lane_dim:
        lines.append(f"Batch invariance is required along {task.lane_dim}: results are compared bit for bit across batches.")
    if task.note:
        lines.append(task.note + ".")
    return " ".join(lines)
