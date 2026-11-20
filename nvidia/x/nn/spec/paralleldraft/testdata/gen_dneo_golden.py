# Generates testdata/dneo_tiny.json with the released DNeo reference code.
# The Go test regenerates the parameters from their names and sizes. REFDIR must hold a package "dneo"
# with modeling_dneo.py, reference.py and configuration_dneo.py from
# https://huggingface.co/J-sandler/Qwen3-4B-DNeo (Apache-2.0; not vendored
# here). Needs torch (CPU is enough), transformers 4.57.1 and numpy.
#
# Usage: python -I gen_dneo_golden.py REFDIR testdata/dneo_tiny.json
import json, sys, zlib
sys.path.insert(0, sys.argv[1])
import torch
from transformers import Qwen3Config
from dneo.configuration_dneo import DNeoConfig
from dneo.modeling_dneo import DNeoDraftModel

torch.manual_seed(2611)
target = Qwen3Config(hidden_size=32, intermediate_size=48, num_hidden_layers=6, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=8, max_position_embeddings=128, rope_theta=1e6,
                     vocab_size=50, tie_word_embeddings=True, rms_norm_eps=1e-6)
cfg = DNeoConfig(target_config=target, block_size=4, num_hidden_layers=2, target_layer_ids=[0, 3, 5],
                 head_rank=8, folded_rank=6, conv_group_size=8, mask_token_id=49,
                 rotary_frequency_dtype="bfloat16", shared_layer_mofa=True)
model = DNeoDraftModel(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        # Generate the same test parameters in Go from their names and sizes.
        x = zlib.crc32(name.encode())
        vals = []
        for _ in range(p.numel()):
            x = (1664525 * x + 1013904223) & 0xffffffff
            vals.append(((x >> 16) - 32768) / 65536)
        t = torch.tensor(vals, dtype=p.dtype).reshape(p.shape)
        if name.endswith("norm.weight"):
            t = 1 + t
        p.copy_(t)
model.draft.rotary_emb.to(dtype=torch.bfloat16)

L, M, B, T, D = 5, 2, 4, 6, 32
prefix = torch.randn(1, L, T, D)
memory = torch.randn(1, 1, M, T, D)
block = torch.randn(1, 1, B, D)
anchors = torch.tensor([[L]])
mvalid = torch.ones(1, 1, M, dtype=torch.bool)
mpos = torch.tensor([[[L, L + 1]]])
with torch.no_grad():
    hidden = model(block, prefix, anchors, memory_features=memory, memory_valid=mvalid, memory_positions=mpos)
    nomem = model(block, prefix, anchors)
    h = model.ar_head
    base = torch.randn(B - 1, cfg.vocab_size)
    rows = hidden[0, 0, 1:]
    prev, logits = 7, []
    for p in range(B - 1):
        proj = h.hidden_projection(rows[p])
        inter = h.predecessor_codebook.weight[prev] * proj
        df2 = torch.nn.functional.linear(inter, h.df2_latent_projection.weight)
        a, b = h.dspark_logit_scale[p], h.df2_logit_scale[p]
        latent = a * h.folded_token_embed.weight[prev] + b * df2
        out = (a + b) * base[p] + torch.nn.functional.linear(latent, h.folded_out_proj.weight)
        logits.append(out)
        prev = int(out.argmax())

import numpy as np
flat = lambda t: [float(str(x)) for x in t.detach().float().reshape(-1).numpy()]
sizes = {k: v.numel() for k, v in model.named_parameters()}
mask = model.conditioner.shared_mofa_candidate_mask.int().tolist()
json.dump(dict(sizes=sizes, mask=mask, prefix=flat(prefix), memory=flat(memory), block=flat(block),
               hidden=flat(hidden), hidden_no_memory=flat(nomem), base=flat(base),
               logits=[flat(x) for x in logits], anchor_token=7),
          open(sys.argv[2], "w"))
