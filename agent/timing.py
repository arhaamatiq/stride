"""The timing protocol, shared by the sandboxed candidate and the trusted baselines.

Per repetition, outside the timed region: fresh random inputs (new tensors, new seeds), a 256 MB
write to flush the 72 MB L2, and the output poisoned with NaN. Then a CUDA event pair around one
call, and a synchronize. 10 warmup calls, 50 timed repetitions, the median is reported.

There is no synchronize between the flush and the start event. The flush keeps the GPU busy for
about 0.3 ms while the host records the start event and launches the call, so the events time
the GPU work rather than the host's launch latency (which would otherwise add 20-40 us to every
call and swamp small kernels). A synchronize after the end event keeps repetitions apart.
"""
from __future__ import annotations

import statistics

import torch

WARMUP = 10
REPS = 50
FLUSH_BYTES = 256 << 20


def poison(t: torch.Tensor):
    if t.is_floating_point():
        t.fill_(float("nan"))
    else:
        t.fill_(-(2 ** 31) + 7 if t.dtype == torch.int32 else -(2 ** 62) + 7)


def time_calls(call, make_inputs, out=None, warmup=WARMUP, reps=REPS, spot=(), on_spot=None):
    """call(inputs, out) runs the operator; make_inputs(i) returns inputs for repetition i.

    Returns per-repetition milliseconds. on_spot(i, result) receives the result of the listed
    repetitions so the caller can check them against a reference.
    """
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    inputs = make_inputs(-1)
    for _ in range(warmup):
        call(inputs, out)
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(reps):
        inputs = make_inputs(i)
        if out is not None:
            poison(out)
        flush.zero_()
        start.record()
        res = call(inputs, out)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
        if i in spot and on_spot is not None:
            on_spot(i, out if out is not None else res)
    del flush
    return times


def median(xs):
    return statistics.median(xs) if xs else float("nan")
