// Package cudatest provides owned CUDA device fixtures, toolchain provenance
// helpers, liveness controls, event-timed benchmarks, write-domain coverage
// contracts, PTX memory-model litmus tests, and device struct layout checks.
//
// Use [RequireOwned] to acquire the cooperative GPU lease and open a device
// with ordered cleanup, [NVCC] and [SkipUnlessTarget] to record toolkit
// provenance in native gates, [Assert] to validate positive/negative liveness
// controls, [RunBench] and [B] to time GPU event spans, [Observe] and
// [CheckOutput] to verify two-fill output coverage, [RunLitmus] to run PTX
// memory-model litmus suites, [VerifyDeviceLayout] to check C++/Go struct
// layouts on hardware, and [SkipOnCompatStack] and [SkipOnCompatLoadFailure]
// to skip what the CUDA forward-compatibility stack is known to refuse.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
package cudatest
