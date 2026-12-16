// Package expguard provides guarded GPU experiment execution, synchronous
// tick-0 telemetry priming, fail-closed ABBA paired statistical qualification,
// and fresh-process repeatability bounds.
//
// Pre-launch admission checks verify GPU lock ownership, free disk space, host
// MemAvailable, resident process blocklists, and active GPU compute contexts
// before creating any output directory. During execution, [RunGuarded] primes
// host and GPU telemetry synchronously before launching the child in its own
// process group, enforces a MemAvailable floor on every tick via process-group
// SIGKILL, and flags interior telemetry gaps whenever a GPU sample exceeds the
// >=1.2s staleness budget.
//
// [EvaluateABBA] aggregates warmups and adjacent (1A,2B)/(4A,3B) pairs across
// ABBA quartets, enforcing mandatory hash-bound [parity.Receipt] verification,
// memory floors, zero interior gaps, consistent GPU UUID, flat sw_power_cap,
// <=3% paired SM clock drift, zero foreign compute apps, and <=0.10 arm CV. Any
// gate violation withholds speedup claims and returns [ExitBlocked] (4).
//
// [EvaluateRepeatability] and [RunRepeatability] compute exact Clopper-Pearson
// upper failure bounds and two-sided [FisherExactP] contingency p-values across
// fresh-process trials, automatically comparing clean versus diverged snapshots
// with [diff.Compare] and rejecting small clean sample counts such as 3/3 as
// [VerdictInsufficientN].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package expguard
