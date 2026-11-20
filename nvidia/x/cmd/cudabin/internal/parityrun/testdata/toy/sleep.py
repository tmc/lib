# A toy subject that hangs.
import time

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()

    def forward(self, a, b):
        time.sleep(3600)
