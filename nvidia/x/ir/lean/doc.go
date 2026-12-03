// Package lean provides a fail-closed 1-to-1 Tile IR to Lean 4 exporter and
// formal obligation verifier.
//
// [ExportTileIR] lowers a validated subset of a [*tileir.Module] together with
// a [contract.LaunchContract] into a self-contained, deterministic Lean 4
// source file containing `TileFunc`, `ControlFlowCfg`, `LaunchContract`, and
// concrete theorem obligations for each requested [contract.Clause] with zero
// `sorry` / `sorryAx`. Unsupported operations fail closed with
// [ErrUnsupportedOp].
//
// [CheckClauses] runs the structural obligation checker in Go. [Verify]
// combines [ExportTileIR], [CheckClauses], and (when Lean 4 is available and
// enabled) machine-checked verification via the `lean` binary, stamping a
// [contract.ProofCertificate] with either [contract.ProverLean4] (only when
// Lean succeeds with zero `sorryAx`) or [contract.ProverStructural].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package lean
