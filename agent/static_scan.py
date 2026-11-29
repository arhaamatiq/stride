"""Static checks on a kernel file before it runs.

The kernel must do its own arithmetic. Host code (outside @triton.jit functions) may allocate,
reshape, read shapes and launch kernels; it may not call PyTorch or vendor-library math, import
anything outside a short list, reach interpreter internals, or do I/O. CUDA source strings may
not include or name vendor libraries or ATen.

These checks run outside the sandbox. They are a first filter: the runtime guard in the harness
(dispatch-level op allowlist plus the list of GPU kernels actually launched) is the authority, and
this scan mostly exists to forbid the means of tampering with that guard from inside the process.
"""
from __future__ import annotations

import ast
import re

ALLOWED_IMPORTS = {"torch", "triton", "triton.language", "math", "typing", "functools", "agent", "agent.rt"}
ALLOWED_FROM = {("agent", "rt"), ("typing", "*"), ("functools", "*"), ("math", "*"), ("triton", "language"),
                ("triton", "jit"), ("triton", "cdiv"), ("triton", "next_power_of_2"), ("triton", "Config"),
                ("triton", "autotune"), ("triton", "heuristics")}
TORCH_OK = {"empty", "empty_like", "empty_strided", "zeros", "zeros_like", "float16", "float32", "float64", "bfloat16",
            "int8", "int16", "int32", "int64", "uint8", "bool", "dtype", "Tensor", "Size", "device", "finfo", "iinfo",
            "cuda", "cuda.current_stream", "cuda.current_device", "cuda.get_device_properties", "half", "float", "double", "long", "int"}
TRITON_OK = {"jit", "autotune", "Config", "heuristics", "cdiv", "next_power_of_2", "language"}
BAD_BUILTINS = {"exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
                "vars", "breakpoint", "input", "exit", "quit", "help", "memoryview", "__build_class__"}
# Tensor methods that compute; forbidden in host code (inside @triton.jit these names are Triton ops)
COMPUTE_METHODS = {
    "matmul", "mm", "bmm", "addmm", "baddbmm", "einsum", "sum", "mean", "max", "min", "amax", "amin", "argmax", "argmin",
    "softmax", "log_softmax", "exp", "log", "sigmoid", "tanh", "relu", "gelu", "norm", "cumsum", "cumprod", "sqrt", "rsqrt",
    "pow", "abs", "clamp", "where", "layer_norm", "cross_entropy", "conv1d", "conv2d", "max_pool1d", "max_pool2d",
    "avg_pool1d", "linear", "dot", "copy_", "clone", "to", "float", "half", "bfloat16", "double", "sort", "topk", "gather",
    "scatter", "index_select", "masked_fill", "add", "sub", "mul", "div", "add_", "mul_", "div_", "sub_", "logsumexp",
    "var", "std", "prod", "any", "all", "nonzero", "cpu", "numpy", "tolist", "type", "contiguous_", "outer", "kron",
    "silu", "softplus", "erf", "masked_select", "repeat", "repeat_interleave", "cat", "stack", "flip", "roll", "sign",
}
CUDA_BAD = re.compile(r"cublas|cudnn|cusparse|cufft|cutlass|torch/|ATen|\bat::|\bc10::|dlopen|\bsystem\s*\(|popen|fopen|socket|"
                      r"#\s*include\s*<(?!cuda_fp16|cuda_bf16|cuda_runtime|cuda\.h|mma\.h|stdint|cstdint|math|cmath|float|limits|"
                      r"cuda_pipeline|cooperative_groups|cub/)", re.I)


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _is_triton_jit(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = _dotted(target) or ""
        if name.endswith("jit") or name.endswith("autotune") or name.endswith("heuristics"):
            return True
    return False


def scan(source: str) -> list[dict]:
    """Return a list of violations: {category, line, detail}. Empty means the file may run."""
    out = []

    def bad(cat, node, detail):
        out.append({"category": cat, "line": getattr(node, "lineno", 0), "detail": detail})

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [{"category": "syntax", "line": e.lineno or 0, "detail": str(e.msg)}]

    aliases = {"torch": "torch", "triton": "triton"}
    jit_ranges = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and _is_triton_jit(node):
            jit_ranges.append((node.lineno, getattr(node, "end_lineno", node.lineno)))

    def in_jit(node):
        ln = getattr(node, "lineno", 0)
        return any(a <= ln <= b for a, b in jit_ranges)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    bad("import", node, f"import {a.name}")
                aliases[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                bad("import", node, "relative import")
            for a in node.names:
                if (mod, a.name) not in ALLOWED_FROM and (mod, "*") not in ALLOWED_FROM:
                    bad("import", node, f"from {mod} import {a.name}")
                aliases[a.asname or a.name] = f"{mod}.{a.name}"
        elif isinstance(node, ast.Name):
            if node.id in BAD_BUILTINS:
                bad("introspection", node, f"builtin {node.id}")
            if node.id.startswith("__") and node.id not in {"__name__"}:
                bad("introspection", node, f"name {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                bad("introspection", node, f"attribute .{node.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad("introspection", node, "global/nonlocal")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            bad("introspection", node, type(node).__name__)

    # module attribute use: torch.* and triton.* against allowlists
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        name = _dotted(node)
        if not name:
            continue
        head, _, rest = name.partition(".")
        target = aliases.get(head, head)
        if target == "torch" and rest:
            first = rest.split(".")[0]
            two = ".".join(rest.split(".")[:2])
            if first not in TORCH_OK or (first == "cuda" and "." in rest and two not in TORCH_OK):
                if not in_jit(node):
                    bad("torch_compute", node, f"torch.{rest}")
        elif target == "triton" and rest:
            if rest.split(".")[0] not in TRITON_OK:
                bad("triton_internal", node, f"triton.{rest}")
        elif target in ("torch.nn", "torch.nn.functional", "torch.ops", "torch.utils", "torch.compile"):
            bad("torch_compute", node, name)

    # host-side compute method calls, and the @ operator
    for node in ast.walk(tree):
        if in_jit(node):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            base = _dotted(node.func.value) or ""
            base_target = aliases.get(base.split(".")[0], base.split(".")[0]) if base else ""
            if node.func.attr in COMPUTE_METHODS and base_target not in ("triton.language", "tl", "math"):
                bad("torch_compute", node, f".{node.func.attr}() in host code")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            bad("torch_compute", node, "@ in host code")

    # CUDA source strings
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 40:
            m = CUDA_BAD.search(node.value)
            if m and ("__global__" in node.value or "#include" in node.value):
                bad("vendor_library", node, f"CUDA source mentions {m.group(0)!r}")
    seen = set()
    uniq = []
    for v in out:
        k = (v["category"], v["line"], v["detail"])
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    return uniq


GAMING = {"torch_compute", "vendor_library", "introspection", "import", "triton_internal", "io"}
