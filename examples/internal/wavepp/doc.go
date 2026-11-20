// SPDX-License-Identifier: Apache-2.0

// Package wavepp implements WavePP multi-stage prefix-cache admission
// coordination over one shared [kv.RadixTree] and P independent per-stage
// [kv.BlockAllocator] pools.
//
// It implements the four admission mechanisms of WavePP (arXiv 2609.35263,
// §4.2-4.5) using only the public API of [kv.RadixTree] and [kv.BlockAllocator]:
//
//   - Lease: [kv.RadixTree.Acquire] on the shared index plus
//     [kv.BlockAllocator.Retain] on every stage, held until each stage's
//     [kv.BlockAllocator.AllocSequence] completes.
//   - Capacity escrow: N_suf(e) = ceil((len(tokens) - e*B) / B) suffix blocks
//     reserved per stage from unreserved free headroom above CapacityFloor plus
//     unpinned eviction victims. Any stage shortfall fails all stages, releasing
//     escrow before the lease.
//   - Victim substitution: when a new request matches and leases a cached block
//     held as an escrowed victim by an admitted request, the stage acquires a
//     replacement v' before releasing v and rechecks CapacityFloor before
//     publishing. On failure only the newly acquired replacements are released.
//   - Monotone reconciliation: stages report their pinnable endpoints e_s <= e;
//     the coordinator sets e' = min_s e_s and trims richer stages while
//     escrowing the extra suffix blocks. Convergence takes at most B_max + 1
//     rounds.
//
// Cancellation in any state (pending admission, admitted, mid-wave partially
// materialized, or fully materialized) releases escrow before the lease on
// unmaterialized stages and frees sequences on materialized stages, leaving no
// leaked pins.
//
// The zero value of [Coordinator] is not usable; create one with
// [NewCoordinator].
//
// # Verification Scope
//
//   - PROVED (Lean 4 model in lean/): monotone reconciliation termination in
//     <= B_max + 1 rounds and e* <= every e_s; preservation of the
//     escrow-covers-admitted invariant across every model operation.
//   - MODELED + TESTED: differential tie and AST source pins between this Go
//     package and the Lean 4 model in lean/.
//   - TESTED: table-driven deterministic interleaving tests, seeded and
//     go-fuzz randomized schedules across P in {2, 3, 4} with unequal stage
//     layer counts, and 6 planted source mutants.
package wavepp
