// Package ptxdrf decides, for a bounded unit of a PTX kernel, whether
// every pair of conflicting shared-memory accesses is ordered by
// happens-before.
//
// The unit is one CTA running the kernel with each loop back edge taken at
// most Options.Unroll times (1 by default, so a loop body runs at most
// twice). It therefore covers pairs within one iteration and between
// adjacent iterations. A pipeline that reuses a buffer every k iterations
// needs Unroll of at least k. Pairs further apart, and the induction that
// would cover every iteration count, are outside this package.
//
// Check reports one of three verdicts per entry:
//
//   - proved: every conflicting pair on every explored path is ordered.
//     Report.Pairs counts the pairs; a proof over zero pairs is vacuous.
//   - race: a pair of accesses by different threads (or a thread and a
//     bulk copy) touch the same byte, at least one writes, and neither
//     happens before the other. The report names both accesses, the
//     byte, the missing edge and the path's uniform conditions.
//   - unknown: an address, guard, barrier or instruction the checker does
//     not model, with the line and the reason.
//
// # Exploration
//
// Each thread of the CTA is evaluated exactly. A register holds a
// per-thread integer plus a linear combination of CTA-uniform unknowns:
// kernel parameters, %ctaid and other uniform special registers, and
// results computed only from uniform inputs. Threads at the same point
// with the same history form a group; a branch whose outcome is known per
// thread splits the group. A branch on a uniform unknown forks the path,
// and the paths' conditions can be checked with an SMT solver
// (Options.Solver; races on unsatisfiable paths are dropped). A branch
// whose outcome is unknown per thread is skipped only when the region up
// to its immediate post-dominator neither touches shared memory nor
// synchronizes; registers it writes become unknown.
//
// # Ordering rules
//
// The checker assumes these rules of the PTX memory model; a proof is a
// proof under them.
//
//  1. Program order: a thread's instructions are ordered in the order it
//     executes them.
//  2. bar.sync, barrier.sync and bar.red with a given id: the kth
//     instance of a barrier is the kth time each thread executes it; all
//     arrivals happen before all departures. Without a thread count, it
//     waits for every thread of the CTA that has not exited. bar.arrive
//     contributes an arrival and does not wait. bar.warp.sync orders the
//     threads of its mask within one warp.
//  3. mbarrier: an arrive (release, CTA scope) happens before a parity
//     wait that observes the completion of the phase the arrive belongs
//     to (acquire). A .relaxed arrive, and a standalone expect_tx (which
//     PTX allows only as .relaxed), count toward the phase but order no
//     memory. A .relaxed wait blocks until it observes its phase but
//     acquires nothing; PTX would make it an acquire pattern when an
//     acquire fence follows it, but fences are not modeled, so such a
//     kernel's unordered pairs are unknown. A phase completes when its arrival count reaches the
//     count given to mbarrier.init and its pending transaction count is
//     zero. Phases are assigned by counting updates in an order consistent
//     with the happens-before graph; the checker then verifies that every
//     update of phase k+1 happens after every update of phase k, and that
//     every use happens after the init, so the assignment holds in every
//     execution. A wait for parity p returns once a phase of parity p
//     has completed: if the last phase known to complete before the wait
//     has parity p, the wait may return at once and adds no edge;
//     otherwise it observes the next phase.
//  4. cp.async.bulk into shared memory: the issue happens before the
//     copy's writes, which happen before its complete_tx on the named
//     mbarrier. A wait that observes the complete_tx is ordered after the
//     copy's writes only, not after what the issuing thread did before
//     the issue. A tensor copy's extent is unknown; its transaction bytes
//     are assumed to match the expect_tx of the issuing thread.
//  5. cp.async.bulk from shared memory (bulk_group): the copy's reads
//     happen before the issuing thread's cp.async.bulk.wait_group that
//     completes its group.
//  6. Proxies: a generic-proxy access followed by a conflicting
//     async-proxy access needs a fence.proxy.async by the thread of the
//     generic access, after it, that happens before the async access.
//     This covers a generic read before an async-proxy write, such as a
//     consumer reading a ring stage before arriving on the barrier that
//     lets the stage be refilled. An async-proxy write followed by a
//     generic access needs only the observed completion.
//
// Further assumptions: arithmetic on the uniform unknowns in addresses
// and branch conditions does not wrap (per-thread integers do wrap); accesses stay inside the shared variable
// whose address they start from, so different variables do not overlap;
// a generic access through an address computed from kernel parameters
// is to global memory; .reqntid or .maxntid (or Options.Block) is the
// launched CTA shape;
// elect.sync elects the lowest lane when Options.ElectLowest is set. A
// kernel that synchronizes through memory (atomics, acquire or release
// accesses, fences other than proxy fences) reports unordered pairs as
// unknown rather than as races, since that synchronization is not modeled.
//
// Not modeled: tcgen05 and wgmma operations and the tensor memory they
// access, non-bulk cp.async, ldmatrix and stmatrix, mbarrier waits on a
// state token, complete_tx, remote and multicast operations, and cluster
// barriers. A kernel that uses them is unknown.
//
// # Where a mechanized proof would be needed
//
// Three steps are argued, not proved: that exploring groups and forking
// on uniform conditions covers every execution of the unit; that the
// phase assignment, once its checks pass, holds in every execution (an
// induction on execution order); and that the vector-clock closure
// computes the transitive happens-before relation. The Lean statements
// in nvidia/x/isa/ptxsync/lean cover mbarrier lifetime and publication
// for straight-line idioms, not these.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package ptxdrf
