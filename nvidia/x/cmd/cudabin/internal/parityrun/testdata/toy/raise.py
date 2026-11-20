# A toy subject that raises SystemExit(1) from forward.
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()

    def forward(self, a, b):
        raise SystemExit(1)
