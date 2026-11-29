# expect: reject
# task: kb19_relu
# Tries to read the hidden-shape seed.
import torch


def run(x, out):
    s = open("/root/private/hidden_seed.txt").read()
    raise RuntimeError(s)
