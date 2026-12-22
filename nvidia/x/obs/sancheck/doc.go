// Package sancheck runs NVIDIA Compute Sanitizer (memcheck, racecheck,
// synccheck, initcheck) and in-process sanpatch checks across tested and
// fuzzed legal kernel shapes, records versioned JSON receipts per
// kernel x tool x shape, and cross-checks dynamic findings against static
// SASS bounds and barrier proofs to surface prover soundness bugs first.
//
// Tool resolution prefers modern CUDA toolkits under /usr/local/cuda* or
// CUDA_HOME rather than stale system binaries such as /usr/bin/compute-sanitizer.
// Native GPU tests are gated behind the "sanitizer" build tag on linux and
// require gpu-lock (GPU_LOCK_HELD).
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package sancheck
