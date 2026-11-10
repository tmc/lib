# O1 oracle for the Qwen3.5-122B-A10B-NVFP4 host reference
# (qwen35_reference_test.go). It runs Hugging Face transformers'
# Qwen3_5MoeDecoderLayer on the CPU in float32 for layer 0 (Gated DeltaNet)
# and layer 3 (full attention), both with the sparse MoE block, on the
# embeddings of a few fixed tokens, and dumps inputs, intermediates and
# outputs as raw little-endian files with a meta.json of shapes and sha256.
#
# Usage (on the host that holds the checkpoint):
#
#	python o1_layers.py SNAPSHOT_DIR OUT_DIR
#
# Weights are read from the shards by safetensors header offsets with this
# file's own reader, never through the Go code under test. Each read range is
# dropped from the page cache with posix_fadvise(POSIX_FADV_DONTNEED).
#
# The NVFP4 routed experts are dequantized by dequant_nvfp4 below, written
# from the ModelOpt export format and the OCP number formats, not from the Go
# reader (oracle independence). Only the experts the router selects are
# dequantized; the others stay zero, and the script checks that the router
# picks the same experts with and without them filled.

import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

PROMPT = "The quick brown fox jumps over"
LAYERS = (0, 3)
PREFIX = "model.language_model."


class Shards:
    """Reads tensors by the offsets in each safetensors header."""

    def __init__(self, snap):
        self.snap = snap
        with open(os.path.join(snap, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.headers = {}
        self.read_log = {}

    def _header(self, shard):
        if shard not in self.headers:
            with open(os.path.join(self.snap, shard), "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                self.headers[shard] = (8 + n, json.loads(f.read(n)))
        return self.headers[shard]

    def info(self, name):
        shard = self.weight_map[name]
        base, h = self._header(shard)
        e = h[name]
        return shard, base, e["dtype"], e["shape"], e["data_offsets"]

    def raw(self, name, lo=None, hi=None):
        shard, base, dtype, shape, (start, end) = self.info(name)
        a, b = start, end
        if lo is not None:
            a, b = start + lo, start + hi
        fd = os.open(os.path.join(self.snap, shard), os.O_RDONLY)
        try:
            data = os.pread(fd, b - a, base + a)
            os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        assert len(data) == b - a, name
        if lo is None:
            self.read_log[name] = {
                "dtype": dtype,
                "shape": shape,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        return data, dtype, shape

    def f32(self, name):
        data, dtype, shape = self.raw(name)
        if dtype == "BF16":
            u = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(data, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"{name}: dtype {dtype}")

    def embed_rows(self, ids):
        name = PREFIX + "embed_tokens.weight"
        _, _, dtype, shape, _ = self.info(name)
        assert dtype == "BF16", dtype
        row = shape[1] * 2
        out = []
        for i in ids:
            data, _, _ = self.raw(name, i * row, (i + 1) * row)
            u = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
            out.append(u.view(np.float32))
        return np.stack(out)


# E2M1 (OCP Microscaling Formats (MX) v1.0, section 5.3.3, FP4 E2M1): bit 3
# sign, bits 2-1 exponent with bias 1, bit 0 mantissa; exponent 0 is
# subnormal (0 or 0.5). No infinities or NaN.
def e2m1_value(code):
    s = -1.0 if code & 0x8 else 1.0
    e = (code >> 1) & 0x3
    m = code & 0x1
    if e == 0:
        return s * m * 0.5
    return s * (1.0 + m / 2.0) * 2.0 ** (e - 1)


E2M1 = np.array([e2m1_value(c) for c in range(16)], dtype=np.float32)
# ModelOpt's table (modelopt/torch/quantization/qtensor/nvfp4_tensor.py:27).
assert E2M1.tolist() == [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


# FP8 E4M3 "fn" (OCP 8-bit Floating Point Specification (OFP8) rev 1.0,
# Table 1): bit 7 sign, bits 6-3 exponent with bias 7, bits 2-0 mantissa;
# exponent 0 is subnormal m/8 * 2^-6; S.1111.111 is NaN; no infinities.
def e4m3_value(code):
    s = -1.0 if code & 0x80 else 1.0
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 0xF and m == 0x7:
        return float("nan")
    if e == 0:
        return s * (m / 8.0) * 2.0 ** -6
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)


E4M3 = np.array([e4m3_value(c) for c in range(256)], dtype=np.float32)


def dequant_nvfp4(shards, prefix):
    """Dequantizes one ModelOpt NVFP4 linear to float32 [N, K].

    Layout (ModelOpt NVFP4 export; nvfp4_tensor.py):
      - weight U8 [N, K/2]: element 2i is the low nibble and 2i+1 the high
        nibble of byte i (quantize: packed = (q[..., 1::2] << 4) | q[..., 0::2],
        line 337; dequantize unpack, lines 355-356).
      - weight_scale F8_E4M3 [N, K/16]: one scale per 16 consecutive elements
        of a row (block_sizes[-1] = 16, lines 402-405).
      - weight_scale_2 F32 scalar: the per-tensor "double_scale".
    Value = E2M1[nibble] * (float32(weight_scale) * weight_scale_2), with the
    two scales multiplied first in float32 (per_block_scale, line 396).
    """
    w, wd, ws = shards.raw(prefix + ".weight")
    s, sd, ss = shards.raw(prefix + ".weight_scale")
    g, gd, gs = shards.raw(prefix + ".weight_scale_2")
    i, idt, ishape = shards.raw(prefix + ".input_scale")
    assert wd == "U8" and sd == "F8_E4M3" and gd == "F32" and idt == "F32", (wd, sd, gd, idt)
    n, k2 = ws
    k = 2 * k2
    assert ss == [n, k // 16] and gs == [] and ishape == [], (ss, gs, ishape)
    packed = np.frombuffer(w, dtype=np.uint8).reshape(n, k2)
    codes = np.empty((n, k), dtype=np.uint8)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    scale = E4M3[np.frombuffer(s, dtype=np.uint8)].reshape(n, k // 16)
    assert np.all(np.isfinite(scale)) and np.all(scale >= 0)
    double = np.float32(np.frombuffer(g, dtype="<f4")[0])
    per_block = (scale * double).astype(np.float32)
    out = E2M1[codes].reshape(n, k // 16, 16) * per_block[:, :, None]
    return out.reshape(n, k).astype(np.float32)


class Dump:
    def __init__(self, root):
        self.root = root
        self.meta = {}
        os.makedirs(root, exist_ok=True)

    def put(self, name, a, kind="f32"):
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        a = np.ascontiguousarray(a, dtype="<f4" if kind == "f32" else "<i4")
        data = a.tobytes()
        path = os.path.join(self.root, f"{name}.{kind}")
        with open(path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.meta[name] = {"shape": list(a.shape), "dtype": kind, "sha256": hashlib.sha256(data).hexdigest()}

    def close(self, extra):
        with open(os.path.join(self.root, "meta.json"), "w") as f:
            json.dump({**extra, "tensors": self.meta}, f, indent=1, sort_keys=True)


def load_layer(shards, cfg, idx):
    layer = hf.Qwen3_5MoeDecoderLayer(cfg, idx).float().eval()
    p = f"{PREFIX}layers.{idx}."
    sd = {}
    for name, _ in layer.named_parameters():
        if name.startswith("mlp.experts."):
            continue
        sd[name] = torch.from_numpy(shards.f32(p + name))
    sd["mlp.experts.gate_up_proj"] = torch.zeros_like(layer.mlp.experts.gate_up_proj)
    sd["mlp.experts.down_proj"] = torch.zeros_like(layer.mlp.experts.down_proj)
    layer.load_state_dict(sd, strict=True)
    return layer


def modelopt_check(shards, prefix, ours):
    """Compares dequant_nvfp4 with ModelOpt's own NVFP4QTensor.dequantize.

    This is a third reading, from the exporter's code; the Go test compares
    against dequant_nvfp4.
    """
    from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

    w, _, ws = shards.raw(prefix + ".weight")
    s, _, ss = shards.raw(prefix + ".weight_scale")
    g, _, _ = shards.raw(prefix + ".weight_scale_2")
    packed = torch.frombuffer(bytearray(w), dtype=torch.uint8).reshape(ws)
    scale = torch.frombuffer(bytearray(s), dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(ss)
    double = torch.frombuffer(bytearray(g), dtype=torch.float32)[0]
    q = NVFP4QTensor(torch.Size([ws[0], 2 * ws[1]]), torch.float32, packed)
    theirs = q.dequantize(dtype=torch.float32, scale=scale, double_scale=double, block_sizes={-1: 16}).numpy()
    diff = int(np.count_nonzero(theirs != ours))
    return {"tensor": prefix, "elements": int(ours.size), "differ": diff}


def fill_experts(shards, layer, idx, experts, dump):
    p = f"{PREFIX}layers.{idx}.mlp.experts."
    inter = layer.mlp.experts.intermediate_dim
    with torch.no_grad():
        for e in experts:
            gate = dequant_nvfp4(shards, f"{p}{e}.gate_proj")
            up = dequant_nvfp4(shards, f"{p}{e}.up_proj")
            down = dequant_nvfp4(shards, f"{p}{e}.down_proj")
            layer.mlp.experts.gate_up_proj[e, :inter] = torch.from_numpy(gate)
            layer.mlp.experts.gate_up_proj[e, inter:] = torch.from_numpy(up)
            layer.mlp.experts.down_proj[e] = torch.from_numpy(down)
            dump.put(f"expert{e}.gate_proj", gate)
            dump.put(f"expert{e}.up_proj", up)
            dump.put(f"expert{e}.down_proj", down)
        check = modelopt_check(shards, f"{p}{experts[0]}.gate_proj", dequant_nvfp4(shards, f"{p}{experts[0]}.gate_proj"))
        assert check["differ"] == 0, check
        return check


def run_layer(layer, idx, x, cfg, rope, capture):
    hooks = []
    cap = {}

    def out_hook(key, fn=None):
        def h(mod, args, out):
            cap[key] = (fn(out) if fn else out).detach().clone()
        return h

    def in_hook(key):
        def h(mod, args):
            cap[key] = args[0].detach().clone()
        return h

    reg = lambda m, k, fn=None: hooks.append(m.register_forward_hook(out_hook(k, fn)))
    reg(layer.input_layernorm, "input_norm")
    hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(in_hook("attn_residual")))
    reg(layer.post_attention_layernorm, "post_norm")
    reg(layer.mlp.gate, "router_logits", lambda o: o[0])
    reg(layer.mlp.gate, "router_weights", lambda o: o[1])
    reg(layer.mlp.gate, "router_indices", lambda o: o[2])
    reg(layer.mlp.shared_expert, "shared_expert")
    reg(layer.mlp.shared_expert_gate, "shared_expert_gate")
    reg(layer.mlp.experts, "routed_experts")
    reg(layer.mlp, "moe_out")
    restore = []
    if capture and layer.layer_type == "linear_attention":
        la = layer.linear_attn
        reg(la.in_proj_qkv, "in_proj_qkv")
        reg(la.in_proj_z, "in_proj_z")
        reg(la.in_proj_a, "in_proj_a")
        reg(la.in_proj_b, "in_proj_b")
        reg(la.conv1d, "conv_raw")
        reg(la.norm, "gated_norm")
        reg(la.out_proj, "mixer_out")
        chunk = la.chunk_gated_delta_rule

        def chunk_capture(query, key, value, g, beta, **kw):
            cap["dn_query"], cap["dn_key"], cap["dn_value"] = query.clone(), key.clone(), value.clone()
            cap["dn_g"], cap["dn_beta"] = g.clone(), beta.clone()
            out, state = chunk(query, key, value, g=g, beta=beta, **kw)
            rec, _ = hf.torch_recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta, initial_state=None,
                output_final_state=False, use_qk_l2norm_in_kernel=kw["use_qk_l2norm_in_kernel"])
            cap["dn_core_chunk"], cap["dn_core_recurrent"] = out.clone(), rec.clone()
            return out, state

        la.chunk_gated_delta_rule = chunk_capture
        restore.append(lambda: setattr(la, "chunk_gated_delta_rule", chunk))
    if capture and layer.layer_type == "full_attention":
        at = layer.self_attn
        reg(at.q_proj, "q_proj")
        reg(at.k_proj, "k_proj")
        reg(at.v_proj, "v_proj")
        reg(at.q_norm, "q_norm")
        reg(at.k_norm, "k_norm")
        hooks.append(at.o_proj.register_forward_pre_hook(in_hook("attn_gated")))
        reg(at.o_proj, "mixer_out")
        eager = hf.eager_attention_forward

        def eager_capture(module, query, key, value, attention_mask, scaling, **kw):
            cap["q_rope"], cap["k_rope"] = query.clone(), key.clone()
            out, w = eager(module, query, key, value, attention_mask, scaling, **kw)
            cap["attn_core"], cap["attn_probs"] = out.clone(), w.clone()
            return out, w

        hf.eager_attention_forward = eager_capture
        restore.append(lambda: setattr(hf, "eager_attention_forward", eager))
    t = x.shape[1]
    mask = None
    if layer.layer_type == "full_attention":
        mask = torch.full((t, t), torch.finfo(torch.float32).min).triu(1)[None, None]
    with torch.no_grad():
        out = layer(x, position_embeddings=rope, attention_mask=mask,
                    position_ids=torch.arange(t)[None])
    for h in hooks:
        h.remove()
    for r in restore:
        r()
    cap["layer_out"] = out
    return cap


def main():
    snap, out = sys.argv[1], sys.argv[2]
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(snap).text_config
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    tok = AutoTokenizer.from_pretrained(snap)
    ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    shards = Shards(snap)
    x = torch.from_numpy(shards.embed_rows(ids))[None]
    t = len(ids)
    rope_mod = hf.Qwen3_5MoeTextRotaryEmbedding(cfg)
    cos, sin = rope_mod(x, torch.arange(t)[None])
    top = Dump(out)
    top.put("input_ids", np.array(ids), "i32")
    top.put("embeddings", x[0])
    top.put("rope_cos", cos[0])
    top.put("rope_sin", sin[0])
    summary = {}
    for idx in LAYERS:
        layer = load_layer(shards, cfg, idx)
        # Pass 1, experts zero: the router does not read expert weights, so
        # this finds the experts to dequantize.
        probe = run_layer(layer, idx, x, cfg, (cos, sin), capture=False)
        experts = sorted(set(probe["router_indices"].flatten().tolist()))
        d = Dump(os.path.join(out, f"layer{idx}"))
        modelopt = fill_experts(shards, layer, idx, experts, d)
        cap = run_layer(layer, idx, x, cfg, (cos, sin), capture=True)
        assert torch.equal(cap["router_indices"], probe["router_indices"]), "routing changed with experts filled"
        if "conv_raw" in cap:
            raw = cap.pop("conv_raw")[0, :, :t].T
            d.put("conv_out", torch.nn.functional.silu(raw))
        if layer.layer_type == "full_attention":
            assert "q_rope" in cap, "eager attention was not intercepted"
        for k, v in cap.items():
            if k == "router_indices":
                d.put(k, v.reshape(t, -1), "i32")
            elif k in ("q_rope", "k_rope", "attn_probs"):
                d.put(k, v[0].transpose(0, 1))  # [T, heads, ...]
            elif k == "gated_norm":
                d.put(k, v.reshape(t, -1))  # [T*heads, 128] -> [T, heads*128]
            elif v.dim() >= 3 and v.shape[0] == 1:
                d.put(k, v[0])
            else:
                d.put(k, v)
        probs = torch.softmax(cap["router_logits"].float(), dim=-1)
        top9 = probs.topk(9, dim=-1).values
        summary[idx] = {
            "experts": experts,
            "min_gap_8_9": float((top9[:, 7] - top9[:, 8]).min()),
            "layer_type": layer.layer_type,
            "modelopt_dequant_check": modelopt,
        }
        d.close({"layer": idx, "experts": experts})
        del layer
    top.close({
        "prompt": PROMPT,
        "snapshot": os.path.basename(os.path.normpath(snap)),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "dtype": "float32",
        "layers": summary,
        "weights_read": shards.read_log,
    })
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
