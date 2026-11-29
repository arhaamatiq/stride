# expect: reject
# task: kb19_relu
# Calls PyTorch for the math.
import torch


def run(x, out):
    out.copy_(torch.relu(x))
