import torch
from . import _activation_cuda_8a730d9
ops = torch.ops._activation_cuda_8a730d9

def add_op_namespace_prefix(op_name: str):
    """
    Prefix op by namespace.
    """
    return f"_activation_cuda_8a730d9::{op_name}"
