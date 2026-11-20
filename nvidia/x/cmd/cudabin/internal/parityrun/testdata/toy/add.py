# A KernelBench-style toy subject: o = a + b.
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, a, b):
        return a + b
