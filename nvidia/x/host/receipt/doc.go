// Package receipt defines the vendor-neutral kernelreceipt/v0 wire format,
// structural and statistical validation rules, gate definition digests, and
// re-execution verification engine for checked GPU kernels.
//
// A [Receipt] records whether a candidate kernel artifact is bit-exact (or
// within declared numerical tolerance) against a reference implementation and
// faster than a baseline kernel artifact by a statistically verified margin
// under interleaved paired timing. Core fields make no vendor, instruction-set,
// or driver assumptions; architecture-specific static facts such as NVIDIA ELF
// .nv.info attributes and 6-clause SASS contracts live under [Extensions].
//
// A lossy candidate, one whose outputs differ from the baseline's on purpose,
// also carries a [Quality] section: a paired evaluation whose verdict
// ([DecideQuality]) is PASS, FAIL or WITHHELD, and is WITHHELD whenever the
// evaluation is too small to decide.
//
// A program candidate, one the verifier re-runs through its own driver
// rather than as a cubin, carries a [Parity] section instead: per-case
// comparisons against declared oracles, which [Verify] recomputes from a
// bundle of stored outputs or re-runs on a device. Gate digests are JCS
// (RFC 8785) over the receipt's own JSON, so a producer in any language can
// compute them; testdata/parity/vectors holds conformance vectors.
//
// Producers record environment variables with [ObserveEnv], which keeps
// allowlisted values and hashes the rest after [NormalizeEnv], and run
// [ResidualCheck] on everything they write so no username or hostname
// leaks into a receipt.
//
// Use [Parse] to decode a receipt strictly (rejecting unknown JSON fields) and
// [Receipt.Validate] to check structural, digest, and statistical invariants.
// Use [Verify] with a [Runner] implementation to re-run the checks named in a
// receipt against candidate and baseline binaries on another machine.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package receipt
