// Package diag provides GPU roofline models, kernel census, evidence records,
// microbenchmark probes, reproducer reduction, sanitizer runners, quarantined
// candidate launches, and workload diagnostics.
//
// [Quarantine] runs one [ReproLaunch] in a child process with its own CUDA
// context, so a kernel that hangs, faults or writes out of bounds is
// reported in a [QuarantineVerdict] and never touches the caller's context.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package diag
