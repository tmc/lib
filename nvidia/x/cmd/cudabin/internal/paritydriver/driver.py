"""Parity driver: run a KernelBench-style program or oracle on one case.

This file is embedded in cudabin and owned by the verifier, not by the
receipt's producer. A receipt records the SHA-256 of the driver that
produced it, and verify runs its own embedded copy and requires the two
digests to be equal.

Usage:

    driver.py subject --file F --entry CLASS --init JSON --case DIR --calls N
    driver.py oracle  --file F --entry CLASS|FUNC [--init JSON] --device cpu|cuda:0 --case DIR

DIR/case.json holds the case:

    {"dims": {"B": 1, ...},
     "inputs":  [{"name": "q", "dtype": "bf16", "shape": [1, 16, 2048, 64]}, ...],
     "outputs": [{"name": "o"}, ...]}

DIR/in/<name>.bin holds each input's raw little-endian bytes, dense and
row-major. Inputs are loaded on the CPU and then moved to the device, in
the order check.py uses. They are passed to the entry positionally, in
the order of "inputs".

Subject mode runs on cuda:0. It instantiates CLASS(*init).to(device).eval()
and, for each call 1..N, runs forward under torch.no_grad() and writes
DIR/out/<call>/<name>.bin.

Oracle mode runs one call on --device. A class entry is instantiated
with --init and called under torch.no_grad(); its single tensor is
written as the first output name. A function entry is called with the
inputs (--init must be absent) and returns a dict of name to tensor.
Every declared output must be present.

--init is a JSON list. An element {"dim": "X"} is replaced by dims["X"];
every other element is passed as is. On a CPU device the driver sets
torch.set_num_threads(1), so a CPU oracle re-run is bitwise.

The driver writes DIR/run.json with these keys: exit (0, or 3 on
failure), calls, threads, device_name, gpu_driver_version (on a CUDA
device), driver_sha256 (the digest of this file), python, torch,
torch_cuda (torch.version.cuda), cuda_toolkit (from
$CUDA_HOME/version.json, the toolkit load_inline compiles with), plus
mode, driver_version, env_keys (the sorted names of the environment
variables it saw) and outputs (name, dtype, shape and sha256 of every
output of every call). On failure run.json holds exit and error_type
only, and the traceback goes to stderr, so run.json carries no
free-form strings such as paths. The caller treats a non-zero exit, a
missing run.json or a missing output as an error, never as a failed
case.

Environment. The caller starts the driver with python -I and an
environment built from empty: the subject's pinned env, plus exactly
these runtime variables when set:

    PATH, HOME, CUDA_HOME, TORCH_EXTENSIONS_DIR, CUDA_VISIBLE_DEVICES

Nothing else is inherited. In particular TORCH_CUDA_ARCH_LIST, MAX_JOBS
and NSA_* reach the program only through its pinned env. env_keys lets
the caller check this.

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
        if isinstance(v, dict) and list(v) == ["dim"]:
            if v["dim"] not in dims:
                raise DriverError("--init names unknown dim %r" % v["dim"])
            v = dims[v["dim"]]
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


def match_outputs(torch, ret, names, is_class):
    if is_class:
        if not isinstance(ret, torch.Tensor):
            raise DriverError("class entry returned %s, want a tensor" % type(ret).__name__)
        return [(names[0], ret)]
    if not isinstance(ret, dict):
        raise DriverError("function entry returned %s, want a dict" % type(ret).__name__)
    missing = [n for n in names if n not in ret]
    if missing:
        raise DriverError("entry returned no output %s" % ", ".join(missing))
    return [(n, ret[n]) for n in names]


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
    import torch

    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda or ""
    info["cuda_toolkit"] = cuda_toolkit_version()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
        info["device_name"] = "cpu"
    else:
        info["device_name"] = torch.cuda.get_device_name(device)
        info["gpu_driver_version"] = gpu_driver_version()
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

    is_class = inspect.isclass(entry)
    if is_class:
        if init is None:
            raise DriverError("class entry %s needs --init" % args.entry)
        fn = entry(*init).to(device).eval()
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
        outputs[str(call)] = write_outputs(torch, args.case, call, match_outputs(torch, ret, names, is_class))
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
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    args = p.parse_args(argv)
    if args.mode == "subject" and (args.init is None or args.device != "cuda:0"):
        p.error("subject mode requires --init and runs on cuda:0")
    if args.mode == "oracle" and args.calls != 1:
        p.error("oracle mode runs one call")

    with open(__file__, "rb") as f:
        own = "sha256:" + hashlib.sha256(f.read()).hexdigest()
    info = {
        "driver_version": DRIVER_VERSION,
        "driver_sha256": own,
        "mode": args.mode,
        "python": platform.python_version(),
        "env_keys": sorted(os.environ),
    }
    try:
        if sys.byteorder != "little":
            raise DriverError("big-endian host")
        run(args, info)
        info["exit"] = 0
    except BaseException as e:  # record every failure, including SystemExit from the program
        traceback.print_exc()
        info = {"exit": 3, "error_type": type(e).__name__}
    with open(os.path.join(args.case, "run.json"), "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
        f.write("\n")
    return info["exit"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
