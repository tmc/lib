"""layer_ref.py runs one Hugging Face transformers decoder layer on random
weights and writes its input, output and weights as safetensors.

usage: python3 layer_ref.py CONFIG.json LAYER POSITIONS SEED OUT.safetensors

The model is built from CONFIG.json with num_hidden_layers = LAYER+1 and a
16-token vocabulary, in float64 with eager attention. A forward pre-hook
replaces layer LAYER's input with random BF16-representable values and a
forward hook captures its output, so the rotary tables and the masks come
from the model's own forward. POSITIONS is a comma-separated list of
position ids, one per token. Every parameter of the layer is random and
rounded to BF16, so the Go side reads it exactly.

The test that calls this owns the weights: nothing is downloaded.
"""

import json
import os
import shutil
import sys
import tempfile

import torch
import transformers
from safetensors.torch import save_file


def main():
    config_path, layer, positions, seed, out = sys.argv[1:6]
    layer, seed = int(layer), int(seed)
    positions = [int(p) for p in positions.split(",")]
    torch.manual_seed(seed)

    with tempfile.TemporaryDirectory() as d:
        shutil.copy(config_path, os.path.join(d, "config.json"))
        cfg = transformers.AutoConfig.from_pretrained(d, num_hidden_layers=layer + 1, vocab_size=16, pad_token_id=None)
    model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager", dtype=torch.float64)
    model.eval()

    def bf16(t):
        return t.to(torch.bfloat16).to(torch.float64)

    block = model.model.layers[layer]
    params = {}
    with torch.no_grad():
        for name, p in block.named_parameters():
            if p.dim() == 1 and "norm" in name:
                v = 0.5 + 0.5 * torch.rand(p.shape, dtype=torch.float64)
            elif p.dim() == 1:
                v = 0.1 * torch.randn(p.shape, dtype=torch.float64)
            else:
                v = torch.randn(p.shape, dtype=torch.float64) * p.shape[1] ** -0.5
            p.copy_(bf16(v))
            params[f"model.layers.{layer}.{name}"] = p.detach().to(torch.float32).contiguous()

    tokens = len(positions)
    hidden = cfg.hidden_size
    layer_in = bf16(torch.randn(1, tokens, hidden, dtype=torch.float64))
    captured = {}

    def pre(module, args, kwargs):
        # The comparison assumes plain causal attention over the tokens in
        # order. transformers treats non-consecutive position ids as packed
        # sequences unless an attention mask is given, so check the mask the
        # layer receives.
        mask = kwargs.get("attention_mask")
        if mask is not None:
            want = torch.ones(tokens, tokens, dtype=torch.bool).tril()
            if not torch.equal(mask[0, 0] == 0, want):
                raise SystemExit("layer_ref.py: layer attention mask is not causal")
        if args:
            return (layer_in,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = layer_in
        return args, kwargs

    def post(module, args, kwargs, output):
        captured["out"] = output[0] if isinstance(output, tuple) else output

    block.register_forward_pre_hook(pre, with_kwargs=True)
    block.register_forward_hook(post, with_kwargs=True)
    with torch.no_grad():
        model.model(
            inputs_embeds=torch.zeros(1, tokens, hidden, dtype=torch.float64),
            attention_mask=torch.ones(1, tokens, dtype=torch.long),
            position_ids=torch.tensor([positions]),
            use_cache=False,
        )

    tensors = dict(params)
    tensors["layer_in"] = layer_in[0].to(torch.float32).contiguous()
    tensors["layer_out"] = captured["out"][0].to(torch.float32).contiguous()
    meta = {"transformers": transformers.__version__, "torch": torch.__version__, "class": type(block).__name__}
    save_file(tensors, out, metadata={"layer_ref": json.dumps(meta)})


if __name__ == "__main__":
    main()
