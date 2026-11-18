# `cudacheck` — Subprocess Python Wrapper for `cudavet` and `cudabin`

`cudacheck` is a zero-dependency Python stdlib wrapper that runs the static
`cudavet` and `cudabin` CLI binaries as subprocesses and parses their JSON
receipts. Go is never called via `ctypes`, `cffi`, or shared-library FFI; the
process boundary and JSON schemas are the sole contract.

## Binary Resolution

Each call locates `cudavet` / `cudabin` in order:
1. Explicit `cudavet_bin=` / `cudabin_bin=` keyword argument.
2. `CUDAVET_BIN` / `CUDABIN_BIN` environment variable.
3. `PATH` lookup via `shutil.which`.

## Usage

```python
from cudacheck import inspect_contract, sass_equiv, vet_cubin

# Check a Triton cubin (file path or compiled_kernel.asm["cubin"] bytes):
res = vet_cubin(
    "triton_add_vec4.cubin",
    params=[8, 8, 8, 4, 8, 8],
    offsets=[4, 0, 0],  # 4-byte slice offset into a 128-bit vectorized tensor
    block=128,
)
assert not res.ok  # LDG.E.128 at add_kernel+0x120

contract = inspect_contract("triton_add_vec4.cubin", require="all")
assert contract.complete

eq = sass_equiv("before.sass", "after.sass")
assert eq.verdict in {"equal", "different", "unknown"}
```

## Running Tests

```sh
CUDAVET_BIN=/path/to/cudavet CUDABIN_BIN=/path/to/cudabin \
  python3 -m unittest discover -s tests -v
```
