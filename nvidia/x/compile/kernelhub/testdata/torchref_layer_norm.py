# torchref_layer_norm.py records reference outputs of kernels-community/layer-norm
# version 1, run through PyTorch, for TestLayerNormNative:
#
#	python3 torchref_layer_norm.py <outdir>
#
# It needs torch with CUDA and the kernels package. It writes, for each op,
# <op>.x0, <op>.gamma, optionally <op>.beta, and <op>.out as raw little-endian
# float32, and ref.json naming the variant it loaded and the SHA-256 of its
# extension module, so the Go test can check that it launches the same binary.
import hashlib
import json
import os
import sys

import kernels
import torch

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
k = kernels.get_kernel("kernels-community/layer-norm", version=1)
so = next(
    p
    for p in (
        os.path.join(os.path.dirname(k.__file__), n)
        for n in os.listdir(os.path.dirname(k.__file__))
    )
    if p.endswith(".so")
)
variant = os.path.basename(os.path.dirname(k.__file__))

rows, cols = 7, 512
epsilon = 1e-5
torch.manual_seed(0)
cases = []
for op, is_rms_norm, with_beta in [
    ("layer_norm", False, True),
    ("rms_norm", True, False),
]:
    x0 = (torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 2).contiguous()
    gamma = (torch.randn(cols, device="cuda", dtype=torch.float32) * 0.5 + 1.0).contiguous()
    beta = (
        (torch.randn(cols, device="cuda", dtype=torch.float32) * 0.25).contiguous()
        if with_beta
        else None
    )
    z = k.dropout_add_ln_fwd(
        x0,
        gamma,
        beta,
        None,  # rowscale
        None,  # colscale
        None,  # x0_subset
        None,  # z_subset
        0.0,   # dropout_p
        epsilon,
        1.0,   # rowscale_const
        rows,  # z_numrows
        None,  # gen
        False, # residual_in_fp32
        is_rms_norm,
    )[0]
    torch.cuda.synchronize()
    x0.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".x0"))
    gamma.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".gamma"))
    if beta is not None:
        beta.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".beta"))
    z.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".out"))
    cases.append({
        "op": op,
        "is_rms_norm": is_rms_norm,
        "has_beta": with_beta,
    })

json.dump(
    {
        "repo": "kernels-community/layer-norm",
        "version": 1,
        "variant": variant,
        "module_sha256": hashlib.sha256(open(so, "rb").read()).hexdigest(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "rows": rows,
        "cols": cols,
        "epsilon": epsilon,
        "cases": cases,
    },
    open(os.path.join(out, "ref.json"), "w"),
    indent=1,
)
print(variant, len(cases), "cases")
