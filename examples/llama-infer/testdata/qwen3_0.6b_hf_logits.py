"""Record float32 eager Transformers logits for a fixed token sequence.

    python3 qwen3_0.6b_hf_logits.py CHECKPOINT_DIR qwen3_0.6b_hf_logits.json

TestQwen3HFLogits compares the host reference Forward against it.
"""
import json, sys, hashlib, os
import torch, transformers
from transformers import AutoModelForCausalLM

ckpt, out = sys.argv[1], sys.argv[2]
torch.backends.cuda.matmul.allow_tf32 = False
model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager")
model.eval()
tokens = [151643, 785, 6722, 315, 9625, 374, 12095, 13]
with torch.no_grad():
    logits = model(torch.tensor([tokens])).logits[0]
probe = [0, 13, 220, 1000, 12095, 151643, 151645]
steps = []
for pos in range(len(tokens)):
    row = logits[pos]
    top = torch.topk(row, 8)
    ids = sorted(set(top.indices.tolist()) | set(probe))
    steps.append({"pos": pos, "argmax": int(row.argmax()), "logits": {str(i): float(row[i]) for i in ids}})
h = hashlib.sha256()
with open(os.path.join(ckpt, "model.safetensors"), "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
json.dump({
    "checkpoint": "mlx-community/Qwen3-0.6B-bf16",
    "checkpoint_sha256": h.hexdigest(),
    "transformers": transformers.__version__,
    "torch": torch.__version__,
    "dtype": "float32", "attn_implementation": "eager",
    "tokens": tokens, "steps": steps,
}, open(out, "w"), indent=1)
print("ok", [s["argmax"] for s in steps])
