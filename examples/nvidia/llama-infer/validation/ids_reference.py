"""Generate a Transformers FP32 reference for one prompt given as token IDs.

    ids_reference.py --checkpoint DIR --prompt-ids FILE --output DIR
                     [--new-tokens 128] [--device cpu|cuda]

FILE is a JSON array of token IDs, or a JSON object with a "prompt_tokens"
array (the report Luminal's llm_chat benchmark writes). Generation is greedy
and ignores EOS, so it always emits --new-tokens tokens, as that benchmark
does.

The output directory gets:

    tokens.json   the prompt and generated token IDs
    logits.f32    one full-vocabulary row per generated token, little-endian
                  float32: row i holds the logits that chose token i
    meta.json     checkpoint revision and digests, library versions, settings

The logits come from one full causal pass over the prompt and all but the
last generated token, not from the incremental generation, so a KV-cache
bug in the reference cannot hide in its own rows. The generated tokens must
equal the argmax of those rows; the script fails otherwise.

The oracle is float32 with eager attention and TF32 disabled. Compare an
engine's rows with llmbench.CompareLogits and llmbench.LuminalTolerance.
"""

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from hf_checkpoint import file_digests, revision


def load_ids(path):
    v = json.loads(Path(path).read_text())
    if isinstance(v, dict):
        v = v["prompt_tokens"]
    if not v or not all(isinstance(x, int) for x in v):
        raise SystemExit(f"{path}: want a nonempty array of token IDs")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--prompt-ids", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    prompt = load_ids(args.prompt_ids)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(args.device)
    model.eval()

    ids = torch.tensor([prompt], device=args.device)
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=args.new_tokens,
            min_new_tokens=args.new_tokens,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
        generated = out[0, len(prompt):].tolist()
        if len(generated) != args.new_tokens:
            raise SystemExit(f"generated {len(generated)} tokens, want {args.new_tokens}")
        full = torch.tensor([prompt + generated[:-1]], device=args.device)
        logits = model(full).logits[0, len(prompt) - 1 :].float().cpu()

    if logits.shape[0] != len(generated):
        raise SystemExit(f"{logits.shape[0]} logit rows for {len(generated)} tokens")
    argmax = logits.argmax(dim=-1).tolist()
    if argmax != generated:
        bad = next(i for i, (a, g) in enumerate(zip(argmax, generated)) if a != g)
        raise SystemExit(f"full-pass argmax differs from generation at token {bad}: {argmax[bad]} vs {generated[bad]}")

    args.output.mkdir(parents=True, exist_ok=True)
    logits.contiguous().numpy().astype("<f4").tofile(args.output / "logits.f32")
    (args.output / "tokens.json").write_text(json.dumps({"prompt": prompt, "generated": generated}) + "\n")
    digests, sources = file_digests(args.checkpoint)
    meta = {
        "checkpoint_revision": revision(args.checkpoint),
        "checkpoint_digests": digests,
        "checkpoint_digest_sources": sources,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "dtype": "float32",
        "attention": "eager",
        "tf32": False,
        "vocab": logits.shape[1],
        "rows": logits.shape[0],
        "ignore_eos": True,
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
