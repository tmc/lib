# A toy subject that exits mid-run, as a crashing candidate would.
import os

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()

    def forward(self, a, b):
        os._exit(1)
