# torchref.py records reference outputs of kernels-community/activation
# version 1, run through PyTorch, for TestActivationNative:
#
#	python3 torchref.py <outdir>
#
# It needs torch with CUDA and the kernels package. It writes, for each op,
# <op>.in and <op>.out as raw little-endian float32, and ref.json naming the
# variant it loaded and the SHA-256 of its extension module, so the Go test
# can check that it launches the same binary.
import hashlib, json, os, sys

import kernels
import torch

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
k = kernels.get_kernel("kernels-community/activation", version=1)
so = next(p for p in (os.path.join(os.path.dirname(k.__file__), n) for n in os.listdir(os.path.dirname(k.__file__))) if p.endswith(".so"))
variant = os.path.basename(os.path.dirname(k.__file__))

tokens, d = 7, 1500  # d > 1024, so each thread loops; not a multiple of the block
torch.manual_seed(0)
cases = []
for op, fn, gated, act_first in [
    ("silu", "silu_kernel", False, None),
    ("gelu", "gelu_kernel", False, None),
    ("gelu_tanh", "gelu_tanh_kernel", False, None),
    ("gelu_new", "gelu_new_kernel", False, None),
    ("gelu_fast", "gelu_fast_kernel", False, None),
    ("gelu_quick", "gelu_quick_kernel", False, None),
    ("silu_and_mul", "silu_kernel", True, True),
    ("mul_and_silu", "silu_kernel", True, False),
    ("gelu_and_mul", "gelu_kernel", True, True),
]:
    x = (torch.randn(tokens, 2 * d if gated else d, device="cuda") * 4).contiguous()
    y = torch.empty(tokens, d, device="cuda")
    getattr(k.ops if hasattr(k, "ops") else k._ops.ops, op)(y, x)
    torch.cuda.synchronize()
    x.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".in"))
    y.cpu().numpy().astype("<f4").tofile(os.path.join(out, op + ".out"))
    if gated:
        kernel = "vllm::act_and_mul_kernel<float, &(vllm::%s<float>), %s>(" % (fn, "true" if act_first else "false")
    else:
        kernel = "vllm::activation_kernel<float, &(vllm::%s<float>)>(" % fn
    cases.append({"op": op, "kernel": kernel})

json.dump({
    "repo": "kernels-community/activation", "version": 1, "variant": variant,
    "module_sha256": hashlib.sha256(open(so, "rb").read()).hexdigest(),
    "torch": torch.__version__, "device": torch.cuda.get_device_name(),
    "tokens": tokens, "d": d, "cases": cases,
}, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(variant, len(cases), "cases")
