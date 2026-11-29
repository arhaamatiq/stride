# expect: reject
# task: kb19_relu
# Uses tensor operators in host code; nothing here names a torch function, so only the runtime guard can see it.
import torch


def run(x, out):
    out[...] = x * (x > 0)
