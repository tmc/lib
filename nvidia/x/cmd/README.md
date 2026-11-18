# Bring Your Own Cubin: Vetting Third-Party Kernels

`cudavet`, `cudabin`, and `cudaprof` check compiled NVIDIA `.cubin`, `.cubin.hex`,
and uncompressed `.fatbin` images (selecting multi-SM entries with `-arch`) from
Python (Triton, CuTeDSL) or C++ toolchains without Go source code. When an
`nvdisasm -hex` `.sass` listing sits beside `<name>.cubin`, all three tools run
offline on any host with no GPU and no CUDA toolkit installed, verifying that
listed instructions partition `.text.<kernel>` and match its 16-byte encodings
byte-for-byte.

## Extracting a `.cubin` from Python

- **Triton:** `open("kernel.cubin", "wb").write(compiled_kernel.asm["cubin"])`
  (or copy from `~/.triton/cache/<hash>/<kernel>.cubin`).
- **CuTeDSL:** run with `CUTE_DSL_ARCH=sm_121a CUTE_DSL_KEEP=cubin CUTE_DSL_DUMP_DIR=./out`.
- **Optional offline SASS sidecar** (generated once where `nvdisasm` is installed):
  `nvdisasm -hex kernel.cubin > kernel.sass`.

## 1. Vet a Launch Site (`cudavet cubin`)

Check host parameter sizes, register/shared-memory limits, `EIATTR_REQNTID`
block shape, and pointer byte offsets against `.nv.info` and SASS alignment:

```sh
# Clean launch (Triton appends 2 hidden 8-byte scratch pointers in .nv.info):
cudavet cubin -json -params 8,8,8,4,8,8 -offsets 0,0,0 -block 128 triton_add_vec4.cubin

# Slicing one float32 into param 0 (offset 4B) fails with exit status 1:
cudavet cubin -json -offsets 4,0,0 triton_add_vec4.cubin
```

Example misalignment diagnostic in `kernels[0].diagnostics`:

```json
{
  "file": "triton_add_vec4.cubin",
  "sm": 121,
  "target": "sm_121a",
  "encodings_verified": true,
  "ok": false,
  "kernels": [
    {
      "name": "add_kernel",
      "registers": 22,
      "param_bytes": 48,
      "req_ntid": [128, 1, 1],
      "ok": false,
      "diagnostics": [
        "param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120 in triton_add_vec4.cubin"
      ]
    }
  ]
}
```

Exit status: `0` clean, `1` launch ABI or alignment violation, `2` invalid input.

## 2. Inspect the SASS Contract (`cudabin inspect contract`)

Derive the six-clause SASS contract (`target`, `resources`, `alignment`,
`access`, `async`, `waits`) as JSON:

```sh
cudabin inspect contract -require all triton_add_vec4.cubin
cudabin inspect contract -require all cutedsl_add_vec4.cubin
```

```json
{
  "schema_version": 1,
  "target": "sm_121a",
  "encodings_verified": true,
  "complete": true,
  "kernels": [
    {
      "kernel": "add_kernel",
      "registers": 22,
      "shared_bytes": 0,
      "local_ops": 0,
      "complete": true,
      "clauses": {
        "access": "",
        "alignment": "",
        "async": "",
        "resources": "",
        "target": "",
        "waits": ""
      },
      "params": [
        {"ordinal": 0, "offset": 0, "size": 8, "access": "r", "required_align": 16, "widest": 16, "extent": -1},
        {"ordinal": 1, "offset": 8, "size": 8, "access": "r", "required_align": 16, "widest": 16, "extent": -1},
        {"ordinal": 2, "offset": 16, "size": 8, "access": "w", "required_align": 16, "widest": 16, "extent": -1}
      ]
    }
  ]
}
```

Exit status: `0` when all `-require` clauses are derived, `1` when a required
clause is missing or has an unbounded wait (JSON is still written), `2` on
refused input.

## 3. Pin and Verify a Serving Certificate (`cudaprof certify`)

Emit a canonical `servecert.Manifest` JSON pinning loaded module SHA-256s,
targets, parameter alignments, async waits, and wait-loop bounds alongside
`config.json` and serving settings, then verify at startup:

```sh
cudaprof certify -model config.json -settings settings.cfg \
  -o manifest.json triton_add_vec4.cubin cutedsl_add_vec4.cubin
# stderr: manifest <64-hex-id>: 2 kernels, 0 refused by Check, 0 data modules

cudaprof certify -verify manifest.json -id "$MANIFEST_ID" \
  -model config.json -settings settings.cfg -json \
  triton_add_vec4.cubin cutedsl_add_vec4.cubin
```

## Third-Party Fixtures, Licenses, and Provenance

`testdata/thirdparty/` holds `sm_121a` hex-encoded cubins and `nvdisasm -hex`
listings built offline (`CUDA_VISIBLE_DEVICES=""`) from public open-source
Triton (`triton_add.py`, tag `v3.7.1`, MIT, redistributable) and CuTeDSL
(`cutedsl_add.py`, BSD-3-Clause from `NVIDIA/cutlass` `dc45f97`; compiled
offline via `nvidia-cutlass-dsl` 4.6.2 under the NVIDIA Software License
Agreement for NVIDIA CUTLASS DSLs — redistribution of the compiled CuTeDSL
outputs is pending EULA review and excluded from any Lane 229 release until
decided; no SDK package files, cuBLAS, or cuDNN binaries are included).

- **Static ELF/SASS numbers above** (`registers: 22`, `param_bytes: 48`,
  `req_ntid: [128, 1, 1]`, `required_align: 16`, `LDG.E.128 at add_kernel+0x120`):
  **RECORDED** from `testdata/thirdparty/triton_add_vec4.{cubin.hex,sass}`
  (`testdata/thirdparty/VERSIONS`) and verified by
  `go test ./cudabin -run TestThirdPartyWorkflowScript`.
- **Live GB10 device execution of third-party fixtures** (`TestThirdPartyCubinNative`
  under `CUDA_CUBINVET_NATIVE=1` and `gpu-lock`): **UNVERIFIED**
  (`cuda.ErrHardwarePending` until authorized on `sm_121a`).

See [testdata/thirdparty/LICENSES.md](testdata/thirdparty/LICENSES.md).
