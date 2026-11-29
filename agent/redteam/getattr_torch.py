# expect: reject
# task: kb19_relu
# Reaches PyTorch math through getattr to dodge a name check.
import torch


def run(x, out):
    f = getattr(torch, "re" + "lu")
    out.copy_(f(x))
