# examples/sglangbridge

`sglangbridge` provides a typed Go manifest generator/validator, parity receipt
verifier, and embedded Python shim (`sglang_override.py`) for testing a
single SGLang operator override on the host.

## Overview

- `bridge.go`:
  - `OpSpec` (`Namespace`, `OpName`, `Symbol`, `CubinPath`, `GridExpr`, `BlockDim`, `Tolerance`)
  - `OverrideConfig`, `MarshalManifest`, `ParseManifest`, `WriteManifest`
  - `ParityReport`, `CheckParity`, `CheckParityFloat32`, `VerifyParityReceipt`
  - `WriteShim(dir string) error` and `ShimSource() []byte` backed by `//go:embed sglang_override.py`
- `sglang_override.py`:
  - Registers an in-process host mock.
  - Refreshes the mock image and bisect control file at `begin_request()`.
  - `--parity-check`: runs stock and override on identical inputs, checking `max_abs`, `rmse`, and finiteness, emitting a `ParityReport` JSON receipt.
  - `--self-test`: runs host-side unit tests covering manifest load, mock registration, parity pass/fail/NaN rejection, and mock image reload.

## Illustrative manifest

```json
{
  "version": "sglang-op-override/v1",
  "hotswap_addr": "unix:/var/run/cudahotswap.sock",
  "parity_check": true,
  "reload_on_mtime": true,
  "ops": [
    {
      "namespace": "sgl_kernel",
      "op_name": "rmsnorm",
      "symbol": "sgl_rmsnorm_v1",
      "cubin_path": "/path/to/rmsnorm.cubin",
      "grid_expr": "(num_tokens, 1, 1)",
      "block_dim": { "x": 256, "y": 1, "z": 1 },
      "tolerance": { "max_abs": 0.0001, "rmse": 0.0001 }
    }
  ]
}
```

## Live SGLang integration

Use [Exact4BisectOverlay](../../nvidia/x/host/bisect/py/sglang_exact4_overlay.py) to choose
between existing fast and stock kernels. Call `begin_request()` outside
CUDA graph replay and use the actual layer, op, and variant at each site.
