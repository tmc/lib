# torchref_rotary.py records reference outputs of kernels-community/rotary
# version 2, run through PyTorch, for TestRotaryNative:
#
#	python3 torchref_rotary.py <outdir>
#
# It needs torch with CUDA and the kernels package. It writes, for each op,
# <op>.x1, <op>.x2, <op>.cos, <op>.sin, <op>.out1, <op>.out2 as raw
# little-endian float32, and ref.json naming the variant it loaded and the
# SHA-256 of its extension module, so the Go test can check that it launches
# the same binary.
import hashlib
import json
import os
import sys

import kernels
import torch

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
k = kernels.get_kernel("kernels-community/rotary", version=2)
so = next(
    p
    for p in (
        os.path.join(os.path.dirname(k.__file__), n)
        for n in os.listdir(os.path.dirname(k.__file__))
    )
    if p.endswith(".so")
)
variant = os.path.basename(os.path.dirname(k.__file__))

n = 1500  # > block_work_size (1024) and not a multiple of it
torch.manual_seed(0)
cases = []
for op, conj in [
    ("rotary", False),
    ("rotary_conj", True),
]:
    x1 = (torch.randn(n, device="cuda", dtype=torch.float32) * 2).contiguous()
    x2 = (torch.randn(n, device="cuda", dtype=torch.float32) * 2).contiguous()
    angles = torch.randn(n, device="cuda", dtype=torch.float32)
    cos = torch.cos(angles).contiguous()
    sin = torch.sin(angles).contiguous()
    out1 = torch.empty_like(x1)
    out2 = torch.empty_like(x2)
    k.apply_rotary(x1, x2, cos, sin, out1, out2, conj)
    torch.cuda.synchronize()
    x1.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".x1"))
    x2.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".x2"))
    cos.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".cos"))
    sin.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".sin"))
    out1.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".out1"))
    out2.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".out2"))
    cases.append({
        "op": op,
        "conj": conj,
    })

json.dump(
    {
        "repo": "kernels-community/rotary",
        "version": 2,
        "variant": variant,
        "module_sha256": hashlib.sha256(open(so, "rb").read()).hexdigest(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "n": n,
        "cases": cases,
    },
    open(os.path.join(out, "ref.json"), "w"),
    indent=1,
)
print(variant, len(cases), "cases")
