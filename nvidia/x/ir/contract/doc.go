// Package contract defines declarative kernel launch contracts, host-side
// preflight validation, and digest-bound proof certificates for Tile IR
// kernels.
//
// A [LaunchContract] describes the target architecture, grid/block/cluster
// bounds, tensor layouts, and formal safety [Clause] obligations required of a
// kernel. [CheckHostLaunch] validates a concrete [HostLaunch] against a
// contract before kernel dispatch. A [ProofCertificate] cryptographically binds
// a verified IR module (and optional cubin) to the proved clauses and prover
// toolchain via [ProofCertificate.VerifyDigest].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package contract
