"""Parity driver: run a KernelBench-style program or oracle on one case.

This file is embedded in cudabin and owned by the verifier, not by the
receipt's producer. A receipt records the SHA-256 of the driver that
produced it, and verify runs its own embedded copy and requires the two
digests to be equal.

Usage:

    driver.py subject --file F --entry CLASS --init JSON --case DIR --calls N [--device D]
    driver.py oracle  --file F --entry NAME  --case DIR [--init JSON] [--device D]

DIR/case.json holds the case:

    {"dims": {"B": 1, ...},
     "inputs":  [{"name": "q", "dtype": "bf16", "shape": [1, 16, 2048, 64]}, ...],
     "outputs": [{"name": "o"}, ...]}

DIR/in/<name>.bin holds each input's raw little-endian bytes, dense and
row-major. Inputs are loaded on the CPU and then moved to the device, in
the order check.py uses. They are passed to the entry positionally, in
the order of "inputs".

Subject mode instantiates CLASS(*init).to(device).eval() and, for each
call 1..N, runs forward under torch.no_grad() and writes
DIR/out/<call>/<name>.bin.

Oracle mode does the same for one call. If NAME is a class, it is
instantiated with --init (default []); if it is a function, it is called
with the inputs and --init must be absent. The entry may return a tensor,
a tuple or list of tensors (matched to "outputs" by position), or a dict
of tensors (matched by name). Every declared output must be present.

--init is a JSON list. A string element "$X" is replaced by dims["X"];
every other element is passed as is. --device defaults to cuda:0. On a
CPU device the driver sets torch.set_num_threads(1), so a CPU oracle is
bitwise reproducible.

On success the driver writes DIR/run.json with status "ok", the driver
version, the device name, the GPU driver version (on a CUDA device), the
Python, torch, torch CUDA, CUDA toolkit ($CUDA_HOME/version.json) and
numpy versions, the torch thread count, the call count, a record (name, dtype, shape,
sha256) for every output of every call, and the sorted names of the
environment variables it saw. On failure it writes run.json with status
"error" and exits 3. The caller treats any non-zero exit, a missing
run.json or a missing output as an error, never as a failed case.

Environment. The caller starts the driver with python -I and an
environment built from empty: the subject's pinned env, plus exactly
these runtime variables when set:

    PATH, HOME, CUDA_HOME, TORCH_EXTENSIONS_DIR, CUDA_VISIBLE_DEVICES

Nothing else is inherited. In particular TORCH_CUDA_ARCH_LIST, MAX_JOBS
and NSA_* reach the program only through its pinned env. run.json's
env_keys lets the caller check this.

The driver imports only the standard library, torch and numpy.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import platform
import sys
import traceback

DRIVER_VERSION = "paritydriver/1"

# Receipt dtype names (SLICE1 §2) to torch dtype attribute names.
DTYPES = {
    "f64": "float64",
    "f32": "float32",
    "f16": "float16",
    "bf16": "bfloat16",
    "f8e4m3": "float8_e4m3fn",
    "f8e5m2": "float8_e5m2",
    "i64": "int64",
    "i32": "int32",
    "i16": "int16",
    "i8": "int8",
    "u64": "uint64",
    "u32": "uint32",
    "u16": "uint16",
    "u8": "uint8",
    "bool": "bool",
}


class DriverError(Exception):
    pass


def torch_dtype(torch, name):
    attr = DTYPES.get(name)
    if attr is None or not hasattr(torch, attr):
        raise DriverError("unsupported dtype %r" % name)
    return getattr(torch, attr)


def dtype_name(torch, dt):
    for name, attr in DTYPES.items():
        if getattr(torch, attr, None) == dt:
            return name
    raise DriverError("output dtype %s has no receipt name" % dt)


def resolve_init(init, dims):
    if not isinstance(init, list):
        raise DriverError("--init must be a JSON list")
    out = []
    for v in init:
        if isinstance(v, str) and v.startswith("$"):
            if v[1:] not in dims:
                raise DriverError("--init %r names an unknown dim" % v)
            v = dims[v[1:]]
        out.append(v)
    return out


def load_case(torch, case_dir, device):
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    tensors = []
    for rec in case["inputs"]:
        dt = torch_dtype(torch, rec["dtype"])
        shape = [int(n) for n in rec["shape"]]
        with open(os.path.join(case_dir, "in", rec["name"] + ".bin"), "rb") as f:
            data = f.read()
        n = 1
        for d in shape:
            n *= d
        want = n * torch.empty((), dtype=dt).element_size()
        if len(data) != want:
            raise DriverError("input %s: %d bytes, want %d" % (rec["name"], len(data), want))
        t = torch.frombuffer(bytearray(data), dtype=dt).reshape(shape)
        tensors.append(t.to(device))
    names = [o["name"] for o in case["outputs"]]
    if not names:
        raise DriverError("case.json declares no outputs")
    return case, tensors, names


def import_file(path, modname):
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise DriverError("cannot import %s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def match_outputs(torch, ret, names):
    if isinstance(ret, torch.Tensor):
        ret = [ret]
    if isinstance(ret, dict):
        missing = [n for n in names if n not in ret]
        if missing:
            raise DriverError("entry returned no output %s" % ", ".join(missing))
        return [(n, ret[n]) for n in names]
    if isinstance(ret, (list, tuple)):
        if len(ret) != len(names):
            raise DriverError("entry returned %d outputs, want %d" % (len(ret), len(names)))
        return list(zip(names, ret))
    raise DriverError("entry returned %s, want a tensor, sequence or dict" % type(ret).__name__)


def write_outputs(torch, case_dir, call, pairs):
    d = os.path.join(case_dir, "out", str(call))
    os.makedirs(d)
    recs = []
    for name, t in pairs:
        if not isinstance(t, torch.Tensor):
            raise DriverError("output %s is %s, not a tensor" % (name, type(t).__name__))
        t = t.detach().contiguous().cpu()
        data = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        with open(os.path.join(d, name + ".bin"), "wb") as f:
            f.write(data)
        recs.append({
            "name": name,
            "dtype": dtype_name(torch, t.dtype),
            "shape": list(t.shape),
            "sha256": "sha256:" + hashlib.sha256(data).hexdigest(),
        })
    return recs


def cuda_toolkit_version():
    home = os.environ.get("CUDA_HOME", "")
    if not home:
        return ""
    try:
        with open(os.path.join(home, "version.json")) as f:
            return json.load(f)["cuda"]["version"]
    except (OSError, ValueError, KeyError):
        return ""


def gpu_driver_version():
    try:
        with open("/proc/driver/nvidia/version") as f:
            first = f.readline()
    except OSError:
        return ""
    for word in first.split():
        if word[:1].isdigit() and "." in word:
            return word
    return ""


def run(args, info):
    import numpy
    import torch

    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda or ""
    info["numpy"] = numpy.__version__
    info["cuda_toolkit"] = cuda_toolkit_version()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
        info["device_name"] = "cpu"
    else:
        info["device_name"] = torch.cuda.get_device_name(device)
        info["gpu_driver"] = gpu_driver_version()
    info["threads"] = torch.get_num_threads()

    case, inputs, names = load_case(torch, args.case, device)
    dims = case.get("dims", {})
    init = None if args.init is None else resolve_init(json.loads(args.init), dims)

    if args.mode == "subject":
        modname, calls = "solution", args.calls
    else:
        modname, calls = os.path.splitext(os.path.basename(args.file))[0], 1
    if calls < 1:
        raise DriverError("--calls must be at least 1")
    mod = import_file(args.file, modname)
    entry = getattr(mod, args.entry, None)
    if entry is None:
        raise DriverError("%s has no entry %s" % (args.file, args.entry))

    if inspect.isclass(entry):
        model = entry(*(init or [])).to(device).eval()
        fn = model
    elif args.mode == "subject":
        raise DriverError("subject entry %s is not a class" % args.entry)
    elif init is not None:
        raise DriverError("--init given for function entry %s" % args.entry)
    else:
        fn = entry

    outputs = {}
    for call in range(1, calls + 1):
        with torch.no_grad():
            ret = fn(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        outputs[str(call)] = write_outputs(torch, args.case, call, match_outputs(torch, ret, names))
    info["calls"] = calls
    info["outputs"] = outputs


def main(argv):
    p = argparse.ArgumentParser(prog="driver.py")
    p.add_argument("mode", choices=["subject", "oracle"])
    p.add_argument("--file", required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--init")
    p.add_argument("--case", required=True)
    p.add_argument("--calls", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)
    if args.mode == "subject" and args.init is None:
        p.error("subject mode requires --init")
    if args.mode == "oracle" and args.calls != 1:
        p.error("oracle mode runs one call")

    info = {
        "driver_version": DRIVER_VERSION,
        "mode": args.mode,
        "python": platform.python_version(),
        "env_keys": sorted(os.environ),
    }
    status = 0
    try:
        if sys.byteorder != "little":
            raise DriverError("big-endian host")
        run(args, info)
        info["status"] = "ok"
    except BaseException as e:  # record every failure, including SystemExit from the program
        info["status"] = "error"
        info["error"] = ("%s: %s" % (type(e).__name__, e))[:2000]
        info["traceback"] = traceback.format_exc()[-4000:]
        status = 3
    with open(os.path.join(args.case, "run.json"), "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
        f.write("\n")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
