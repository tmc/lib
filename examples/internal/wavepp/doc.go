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
//   - Fast reuse hints (§4.3): optional per-stage [ShardedHintIndex] keyed by
//     128-bit chained prefix hashes (Eq. 5), probed lock-free relative to the
//     coordinator mutex with O(log N) gallop + bisect for dense attention
//     blocks and reverse sparse scanning for recurrent checkpoints. Hints are
//     purely advisory and may be stale under concurrent eviction;
//     [Coordinator.AdmitWithHint] always runs the full authoritative walk,
//     lease, reconciliation, and capacity escrow.
//
// Cancellation in any state (pending admission, admitted, mid-wave partially
// materialized, or fully materialized) releases escrow before the lease on
// unmaterialized stages and frees sequences on materialized stages, leaving no
// leaked pins.
//
// The zero value of [Coordinator] is not usable; create one with
// [NewCoordinator].
//
// # RadixTree Granularity
//
// In examples/llama-infer, the active bf16 CUDA serving prefix cache
// (serve_prefix_cache.go) uses [kv.PrefixBlockCache] (16-token single-block
// hash table), not [kv.RadixTree]. The paged prefix cache
// (prefix_cache_paged.go, behind LLAMA_INFER_PAGED_PREFIX=1) uses
// [kv.RadixTree] with multi-block segments inserted in one call and split on
// divergence.
//
// By default [Coordinator] inserts one block per [kv.RadixTree] node so tree
// eviction and the Lean differential model operate at single-block granularity.
// Setting [Config.MultiBlockNodes] switches insertion to production
// prefix_cache_paged.go multi-block granularity. All lease, capacity-escrow,
// victim-substitution, reconciliation, and leak-free drain invariants carry
// over: a partial-segment [kv.RadixTree.Acquire] conservatively over-pins the
// tail of its containing [kv.RadixNode] until release (never under-pinning),
// [kv.RadixTree.Insert] splits preserve parent refcounts, and
// [Coordinator.EvictTree] converts every escrowed victim block in an evicted
// multi-block leaf atomically to free escrow.
//
// # Claim Scope
//
// Host tests and Lean proofs verify admission safety and termination. The
// sharded hint index (§4.3) is measured on host CPU via paired timing with A/A
// null controls (WAVEPP_BENCH_HINT=1). Single-GPU P=2 runs on GB10 validate
// end-to-end serving correctness alongside pdsim-modelled multi-stage cost;
// multi-GPU PP throughput scaling is deferred and no multi-GPU speedup claim
// is made here.
//
// # Verification Scope
//
//   - PROVED (Lean 4 model in lean/): monotone reconciliation termination in
//     <= B_max + 1 rounds and e* <= every e_s; preservation of the
//     escrow-covers-admitted invariant across every model operation.
//   - MODELED + TESTED: differential tie and AST source pins between this Go
//     package and the Lean 4 model in lean/, plus live TLA+ trace checking via
//     fuzztape/tlaplus against testdata/WavePPEscrow.tla.
//   - TESTED: table-driven deterministic interleaving tests, fuzztape Machine +
//     synctest Bubble/sched/budget/stats suites (including 100/100 deterministic
//     replay, multi-block RadixTree granularity, and stale-hint admission
//     fuzzing) across P in {2, 3, 4} with unequal stage layer counts, and 7
//     planted source mutants (M1-M7) run via go test -overlay in t.TempDir().
package wavepp
