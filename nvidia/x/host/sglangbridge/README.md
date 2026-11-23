# nvidia/x/host/sglangbridge

`sglangbridge` provides a typed Go manifest generator/validator, parity receipt
verifier, and embedded Python shim (`sglang_override.py`) for overriding a
single SGLang CUDA operator via `torch.library.impl` and live CUBIN reloading.

## Overview

- `bridge.go`:
  - `OpSpec` (`Namespace`, `OpName`, `Symbol`, `CubinPath`, `GridExpr`, `BlockDim`, `Tolerance`)
  - `OverrideConfig`, `MarshalManifest`, `ParseManifest`, `WriteManifest`
  - `ParityReport`, `CheckParity`, `CheckParityFloat32`, `VerifyParityReceipt`
  - `WriteShim(dir string) error` and `ShimSource() []byte` backed by `//go:embed sglang_override.py`
- `sglang_override.py`:
  - Registers `torch.library.impl("<namespace>::<op_name>", "CUDA", ...)` when PyTorch is installed, or an in-process mock registry when running host-only tests without PyTorch.
  - Reloads the target `.cubin` on file mtime/SHA-256 change without restarting the SGLang worker.
  - `--parity-check`: runs stock and override on identical inputs, checking `max_abs`, `rmse`, and finiteness, emitting a `ParityReport` JSON receipt.
  - `--self-test`: runs host-side unit tests covering manifest load, mock registration, parity pass/fail/NaN rejection, and live CUBIN hot-reload.

## Manifest Example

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

## Status

Host manifest, parity verification, and mock-mode Python shim tests are
verified on the host. Native CUDA execution via `libcuda` and
`torch.library.impl` on a GPU device is hardware-pending.
