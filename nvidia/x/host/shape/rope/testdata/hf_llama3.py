# hf_llama3.py writes hf_llama3.json: the float32 bits of the default and the
# llama3-scaled inverse frequencies that transformers computes for four configs.
# Run with transformers and torch installed: python3 hf_llama3.py hf_llama3.json
import json, math, sys, numpy as np, torch, transformers
from transformers import LlamaConfig
from transformers.modeling_rope_utils import _compute_llama3_parameters

def hf(theta, hd, factor, low, high, orig):
    c = LlamaConfig(hidden_size=hd * 4, max_position_embeddings=131072, num_attention_heads=4, head_dim=hd,
        rope_parameters={"rope_type": "llama3", "rope_theta": theta, "factor": factor,
            "low_freq_factor": low, "high_freq_factor": high, "original_max_position_embeddings": orig})
    inv, _ = _compute_llama3_parameters(c, "cpu")
    assert inv.dtype == torch.float32
    return inv.numpy()

def default(theta, hd):
    return (1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))).numpy()

cfgs = [
    ("llama3.2-1b", 500000.0, 64, 32.0, 1.0, 4.0, 8192),
    ("llama3.1-8b", 500000.0, 128, 8.0, 1.0, 4.0, 8192),
    ("stress-factors", 500000.0, 256, 6.3, 1.3, 3.7, 6000),
]
# stress-boundary puts one wavelength exactly on each band edge, and picks
# edges where the smooth-band formula and the outer band give different
# float32 values, so a < written as <= (or > as >=) changes the result.
f32 = np.float32
def edge_ok(w, inv, orig, low, high, factor, at_low):
    s = f32(f32(f32(f32(1) / w) * f32(orig)) - f32(low)) / f32(high - low)
    sm = f32(f32(f32(f32(1) - s) * inv) / f32(factor)) + f32(f32(s) * inv)
    return sm != (f32(inv / f32(factor)) if at_low else inv)
def boundary(theta, hd, orig, factor):
    d = default(theta, hd)
    w = (2 * math.pi / torch.from_numpy(d)).numpy()
    for jl in range(hd // 2 - 1, 0, -1):
        for jh in range(1, jl):
            low, high = orig / float(w[jl]), orig / float(w[jh])
            if f32(orig / low) != w[jl] or f32(orig / high) != w[jh]:
                continue
            if edge_ok(w[jl], d[jl], orig, low, high, factor, True) and edge_ok(w[jh], d[jh], orig, low, high, factor, False):
                return low, high
    raise SystemExit("no boundary config")
low, high = boundary(10000.0, 64, 6000, 4.0)
cfgs.append(("stress-boundary", 10000.0, 64, 4.0, low, high, 6000))
# stress-rounding also has one wavelength on each edge (pairs 40 and 30);
# there the float32 rounding of 2*pi/inv_freq and of high-low decide bits.
w = (2 * math.pi / torch.from_numpy(default(10000.0, 128))).numpy()
low, high = 4096 / float(w[40]), 4096 / float(w[30])
assert f32(4096 / low) == w[40] and f32(4096 / high) == w[30]
cfgs.append(("stress-rounding", 10000.0, 128, 4.0, low, high, 4096))
out = []
for name, theta, hd, f, lo, hi, o in cfgs:
    inv = hf(theta, hd, f, lo, hi, o)
    out.append({"name": name, "theta": theta, "head_dim": hd, "factor": f, "low": lo, "high": hi, "orig": o,
        "bits": [int(x) for x in inv.view(np.uint32)], "default_bits": [int(x) for x in default(theta, hd).view(np.uint32)]})
    print(name, "low", repr(lo), "high", repr(hi), inv[:2], inv[-2:])
print("transformers", transformers.__version__, "torch", torch.__version__)
with open(sys.argv[1], "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(x) for x in out) + "\n]\n")
