"""Write conformance vectors for the slice-1 normative ops, computed with
PyTorch exactly as nsalib.case_inputs does, plus the real NSA s0 inputs.

usage: ops_vectors.py CHECKDIR SMALL_OUT.json NSA_OUTDIR
SMALL_OUT.json holds small synthetic vectors (hex bytes) for testdata.
NSA_OUTDIR gets raw bf16 blobs of s0/{nominal,large_qkv,vout_shift_100}
q, k, v from nsalib.case_inputs(device="cpu"), plus nsa-inputs.json.
"""
import json, sys
from pathlib import Path
import torch

check, small_out, nsa_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(check / "stage" / "scripts"))
import nsalib as L


def hexb(t):
    return t.contiguous().view(torch.int16).numpy().tobytes().hex()


# The three op bodies, copied from nsalib (_scale and case_inputs).
def op_scale(t, s):
    return (t.float() * s).to(t.dtype)


def op_channel_scale(t, idx, s):
    vf = t.float()
    vf[..., idx] *= s
    return vf.to(torch.bfloat16)


def op_channel_shift(t, idx, s):
    vf = t.float()
    typ = vf.abs().amax(dim=tuple(range(t.dim() - 1))).median()
    vf[..., idx] += s * typ
    return vf.to(torch.bfloat16)


def discriminating(k, count=4):
    """bf16 values x in [1, 4) where an f32-computed x*k and a single
    f64-to-bf16 rounding of x*k differ: the vectors then pin the compute
    precision."""
    xs = torch.arange(0x3f80, 0x4080, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    f32 = (xs.float() * k).to(torch.bfloat16).float()
    p = xs.double() * k
    m, e = torch.frexp(p)
    q = torch.ldexp(torch.ones_like(p), torch.clamp(e - 1, min=-126) - 7)
    f64 = (torch.round(p / q) * q).float()
    return xs[f32 != f64][:count]


vecs = []
for seed, shape in [(1, (1, 2, 5, 4)), (2, (2, 1, 3, 7)), (3, (1, 1, 9, 6))]:
    torch.manual_seed(seed)
    x = torch.randn(*shape, dtype=torch.bfloat16)
    # include values whose f32 product needs rounding to bf16
    x.view(-1)[0] = torch.tensor(1.00390625 * 3, dtype=torch.bfloat16)
    if seed == 1:
        d = torch.cat([discriminating(1.1), discriminating(1e-2)])
        assert d.numel() >= 4, d
        x.view(-1)[1:1 + d.numel()] = d
    D = shape[-1]
    cases = [
        ({"op": "scale", "k": 8.0}, op_scale(x, 8.0)),
        ({"op": "scale", "k": 1e-2}, op_scale(x, 1e-2)),
        ({"op": "scale", "k": 1.1}, op_scale(x, 1.1)),
        ({"op": "channel_scale", "axis": -1, "index": 1, "k": 16.0}, op_channel_scale(x, 1, 16.0)),
        ({"op": "channel_scale", "axis": -1, "index": D - 1, "k": 0.3}, op_channel_scale(x, D - 1, 0.3)),
        ({"op": "channel_shift", "axis": -1, "index": 1, "k": 100.0, "stat": "lower_median_channel_absmax"}, op_channel_shift(x, 1, 100.0)),
        ({"op": "channel_shift", "axis": -1, "index": 0, "k": 10.0, "stat": "lower_median_channel_absmax"}, op_channel_shift(x, 0, 10.0)),
    ]
    for op, y in cases:
        op = dict(op, tensor="v", compute="f32")
        vecs.append({"seed": seed, "dtype": "bf16", "shape": list(shape), "op": op, "in": hexb(x), "want": hexb(y)})
small_out.write_text(json.dumps(vecs, indent=1) + "\n")

nsa_out.mkdir(parents=True, exist_ok=True)
meta = {}
for case in ["nominal", "large_qkv", "vout_shift_100"]:
    q, k, v = L.case_inputs(L.SHAPES[0], case, device="cpu")
    for name, t in zip("qkv", (q, k, v)):
        p = nsa_out / f"s0_{case}_{name}.bf16"
        p.write_bytes(t.contiguous().view(torch.int16).numpy().tobytes())
        meta[f"s0/{case}/{name}"] = {"file": p.name, "shape": list(t.shape)}
(nsa_out / "nsa-inputs.json").write_text(json.dumps({"outlier_channel": L.OUTLIER_CH, "tensors": meta}, indent=1) + "\n")
print("ok", len(vecs), "vectors")
