# TestPyTorchExportImportRoundtrip exchanges small CPU tensors with Go.
# Use struct for the wire format so the test needs only PyTorch.
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

if importlib.util.find_spec("torch") is None:
    sys.exit(77)
import torch

src, model, dst = map(Path, sys.argv[1:])
manifest = json.loads((src / "manifest.json").read_text())
if manifest["format"] != "swepretrain-ckpt-v1":
    raise ValueError(manifest["format"])
data = (src / manifest["file"]).read_bytes()
if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
    raise ValueError("checkpoint checksum mismatch")

state = {}
for t in manifest["tensors"]:
    if t["dtype"] != "float32":
        raise ValueError(t["dtype"])
    start, size = t["offset"], t["nbytes"]
    values = struct.unpack(f"<{size // 4}f", data[start:start + size])
    tensor = torch.tensor(values, dtype=torch.float32, device="cpu")
    state[t["name"]] = tensor.reshape(t["shape"])

torch.save(state, model)
state = torch.load(model, map_location="cpu", weights_only=True)

# Write a different order so the reader must use the new offsets.
payload = bytearray()
tensors = []
for name in sorted(state, reverse=True):
    tensor = state[name]
    raw = struct.pack(f"<{tensor.numel()}f", *tensor.flatten().tolist())
    tensors.append({
        "name": name, "dtype": "float32", "shape": list(tensor.shape),
        "offset": len(payload), "nbytes": len(raw),
    })
    payload.extend(raw)

dst.mkdir()
(dst / "weights.bin").write_bytes(payload)
(dst / "manifest.json").write_text(json.dumps({
    "format": "swepretrain-ckpt-v1",
    "file": "weights.bin",
    "sha256": hashlib.sha256(payload).hexdigest(),
    "tensors": tensors,
}))
