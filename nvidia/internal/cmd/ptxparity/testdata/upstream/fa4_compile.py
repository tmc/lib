# Compile-only FlashAttention-4 (CuTe DSL) kernels to PTX for sm_100a.
#
# Usage: python fa4_compile.py CASE DUMPDIR
#
# Tensors are FakeTensorMode tensors and the JIT cache is off, so every
# kernel the call would launch is compiled and its PTX kept, and nothing
# runs on a GPU. Shapes follow the reproductions in the upstream issues.
#
#	fwdbwd  dense forward and backward, head dim 128 (issues 3197, 3258, 3261)
#	mla     MLA forward, 1-CTA (num_splits=3, 16 and 64 heads) and 2-CTA (issues 3197, 3262, 3264)
#	sparse  sparse MLA forward and backward, 24 and 128 heads (PR 3208, issues 3260, 3264)
import os
import sys

case, dump = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(dump, exist_ok=True)
os.environ.update({
    "CUTE_DSL_ARCH": "sm_100a",
    "FLASH_ATTENTION_ARCH": "sm_100a",
    "FLASH_ATTENTION_NUM_SMS": "148",
    "CUTE_DSL_KEEP": "ptx",
    "CUTE_DSL_LINEINFO": "1",
    "CUTE_DSL_DUMP_DIR": dump,
    "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "0",
})

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from flash_attn.cute.interface import _flash_attn_fwd, flash_attn_func


def bf16(*shape, grad=False):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=grad)


def fwdbwd():
    q, k, v = (bf16(2, 1024, 8, 128, grad=True) for _ in range(3))
    out = flash_attn_func(q, k, v)
    (out[0] if isinstance(out, tuple) else out).sum().backward()


def mla():
    k, v = bf16(2, 1024, 1, 64), bf16(2, 1024, 1, 512)
    os.environ["FLASH_ATTENTION_MLA_1CTA"] = "1"
    for nh in (16, 64):
        q, qv = bf16(2, 128, nh, 64), bf16(2, 128, nh, 512)
        _flash_attn_fwd(q=q, k=k, v=v, qv=qv, causal=False, num_splits=3, return_lse=True)
    os.environ["FLASH_ATTENTION_MLA_1CTA"] = "0"
    q, qv = bf16(2, 128, 16, 64), bf16(2, 128, 16, 512)
    _flash_attn_fwd(q=q, k=k, v=v, qv=qv, num_splits=1, return_lse=True)


def sparse():
    for b, h in ((1, 24), (2, 128)):
        sq, sk, topk = 128, 1024, 1024
        q, qv = bf16(b, sq, h, 64, grad=True), bf16(b, sq, h, 512, grad=True)
        k, v = bf16(b, sk, 1, 64, grad=True), bf16(b, sk, 1, 512, grad=True)
        idx = torch.rand(b, sq, sk, device="cuda").topk(topk, dim=-1).indices.to(torch.int32).contiguous()
        out, _ = flash_attn_func(q, k, v, qv=qv, gather_kv_indices=idx, causal=False,
                                 window_size=(None, None), pack_gqa=True, num_splits=1, deterministic=False)
        torch.autograd.grad(out, (q, k, v, qv), torch.randn_like(out))


cases = {"fwdbwd": fwdbwd, "mla": mla, "sparse": sparse}
with FakeTensorMode():
    cases[case]()
print("compiled", case, sorted(f for f in os.listdir(dump) if f.endswith(".ptx")))
