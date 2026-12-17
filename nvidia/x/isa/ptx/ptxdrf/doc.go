// Package ptxdrf decides, for a bounded unit of a PTX kernel, whether
// every pair of conflicting shared-memory accesses is ordered by
// happens-before.
//
// The unit is one CTA running the kernel with each loop back edge taken at
// most Options.Unroll times (1 by default, so a loop body runs at most
// twice). A thread that would take a back edge once more stops there; if
// it could still reach a shared or global access or a synchronization,
// the verdict is unknown ("unroll bound reached"), though a race found
// before the bound stands. A loop whose trip count exceeds the bound is
// proved for every trip count only by barrier induction (see Loops).
//
// Check reports one of four verdicts per entry:
//
//   - proved: every conflicting pair on every explored path is ordered,
//     and there is at least one. Report.Pairs counts the pairs.
//   - vacuous: nothing failed, but no conflicting pair was checked. The
//     entry's memory accesses are global, local or const, never reached
//     on a completed path, or in no conflicting pair; Report.Accesses
//     and Report.Excluded count them. An entry with no CTA shape that
//     cannot touch shared memory is vacuous without being explored.
//   - race: a pair of accesses by different threads (or a thread and a
//     bulk copy) touch the same byte, at least one writes, and neither
//     happens before the other. The report names both accesses, the
//     byte, the missing edge and the path's uniform conditions. An
//     mbarrier operation that does not happen before the object's
//     mbarrier.inval is a race on the object. A wait that can never
//     return, or an init of a valid mbarrier, is a fault
//     (Report.Faults), also reported as race.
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
//  3. mbarrier: an arrive (release, CTA scope) happens before a
//     parity wait that observes the completion of the phase the arrive
//     belongs to (acquire). A .relaxed arrive, and a standalone
//     expect_tx (which PTX allows only as .relaxed), count toward the
//     phase but order no memory. A .relaxed wait blocks until it
//     observes its phase but acquires nothing. A release fence (sc,
//     acq_rel, release, or membar) before a relaxed update in program
//     order releases what the thread did before the fence, and an
//     acquire fence (sc, acq_rel, acquire, or membar) after a relaxed
//     wait acquires the phase from the fence on: the patterns of PTX 8.8.
//     A phase completes when its arrival count reaches the count given to
//     mbarrier.init and its pending transaction count is zero. Phases
//     are assigned by counting updates in an order consistent with the
//     happens-before graph; the checker then verifies that every update
//     of phase k+1 happens after every update of phase k, and that
//     every use happens after the init, so the assignment holds in
//     every execution. A wait for parity p returns once a phase of
//     parity p has completed: if the last phase known to complete
//     before the wait has parity p, the wait may return at once and
//     adds no edge; otherwise it observes the next phase. A wait's
//     result may reach its retry branch through "selp x, 1, 0, p" and
//     "setp.eq" or "setp.ne" of x against 0, and inline assembly may
//     name its predicate without a % prefix. A
//     test_wait or try_wait whose result is not a retry loop is a
//     one-shot test, run by one thread: the path forks on its result,
//     true observing the phase as a wait does, false observing nothing.
//  4. cp.async.bulk into shared memory: the issue happens before the
//     copy's writes, which happen before its complete_tx on the named
//     mbarrier. A wait that observes the complete_tx is ordered after the
//     copy's writes only, not after what the issuing thread did before
//     the issue. A tensor copy's extent is its box in the tensor map,
//     which the PTX does not hold: the copy surely writes its first
//     byte, and a pair beyond it is unknown. Its transaction bytes are
//     assumed to match the expect_tx of the issuing thread, so its
//     phase completes on its arrivals.
//  5. cp.async.bulk from shared memory (bulk_group): the copy's reads
//     happen before the issuing thread's cp.async.bulk.wait_group that
//     completes its group. A full wait_group carries a completion's
//     implicit proxy fence; a wait_group.read waits only for the reads,
//     so a later generic write to the source needs a fence.proxy.async
//     by the issuing thread after the wait that happens before the
//     write.
//  6. Proxies: a generic-proxy access followed by a conflicting
//     async-proxy access needs a fence.proxy.async on a happens-before
//     path from the one to the other: by any thread, after the generic
//     access and before the async access.
//     This covers a generic read before an async-proxy write, such as a
//     consumer reading a ring stage before arriving on the barrier that
//     lets the stage be refilled. An async-proxy write followed by a
//     generic access needs only the observed completion.
//
// Further assumptions: arithmetic on the uniform unknowns in addresses
// and branch conditions does not wrap (per-thread integers do wrap);
// accesses stay inside the shared variable whose address they start
// from, so different variables do not overlap; a generic access through
// an address computed from kernel parameters is to global memory;
// .reqntid or .maxntid (or Options.Block) is the launched CTA shape;
// elect.sync elects the lowest lane when Options.ElectLowest is set. A
// kernel that synchronizes through memory (atomics, or acquire, release,
// relaxed or volatile accesses) reports unordered pairs as unknown
// rather than as races, since that synchronization is not modeled.
// Memory fences synchronize only through the mbarrier patterns of rule
// 3.
//
// Not modeled: tcgen05 and wgmma operations and the tensor memory they
// access, non-bulk cp.async, ldmatrix and stmatrix, mbarrier waits on a
// state token, complete_tx, remote and multicast operations, and cluster
// barriers. A kernel that uses them is unknown.
//
// Not checked, so a proof says nothing about them: hangs (a wait that
// never completes ends its trace); the lifetime of an mbarrier object
// (init, inval, reuse) beyond init-before-use; and accesses to an
// initialized mbarrier object by anything other than mbarrier operations.
//
// # Loops
//
// A loop that reaches the unroll bound is proved for every trip count by
// barrier induction when all of these hold; otherwise its bound note
// stands, with a note naming the failed condition:
//
//   - S1: it is a natural loop with no nested loop, and every thread
//     leaves it in the same iteration: each exit branch is a uniform
//     condition, and the loop has no ret, exit, trap or call.
//   - S2: a full-CTA barrier B (bar.sync, barrier.sync or bar.red,
//     unguarded, with no thread count or one covering the CTA) lies on
//     every path from the header to a back edge, so every thread runs
//     it in every iteration. PTX 9.7.15.1: with no count, all threads
//     of the CTA participate, and the barrier is reinitialized for
//     immediate reuse.
//   - S3: each register the loop writes is affine, written once per
//     iteration by an unguarded scalar integer add or sub, without .sat
//     or .cc, of a constant or of a register the loop does not write
//     holding one known integer in every thread; any other becomes
//     unknown.
//   - S4: the loop holds no mbarrier, cp, wgmma or tcgen05 operation
//     and no barrier other than full-CTA and warp barriers.
//
// The base is the unit itself, which covers the loop's first two
// iterations. The step explores the entry again, and moves each group
// that reaches the header to iteration J >= 1, a new uniform unknown:
// affine registers become their entry value plus J steps, and the
// other registers the loop writes become unknown. It takes the back
// edge once, so it covers iterations J and J+1 and the exits from
// both. Accesses before the header are left to the base. Two accesses
// separated by an instance of B are ordered (8.9.4, 8.9.5); two in the
// same segment between instances of B lie in the base or in the step
// for some J. Races the step finds are reported with J in their path
// and iterations counted from J+1.
//
// The proof assumes affine registers do not wrap for any J below the
// trip count. That is an assumption about the kernel, like the one on
// uniform unknowns above, not a PTX rule; Report.Induction names each
// loop so proved with it.
// Asynchronous copies and mbarrier rings are not inducted over, and a
// loop whose step stops at another loop's unroll bound is not proved.
//
// A loop that neither touches shared memory nor synchronizes, and has
// one exit target, is skipped at the unroll bound instead: the registers
// it writes become unknown, as for a branch whose outcome is unknown per
// thread.
//
// # Rule ledger
//
// Each ordering rule, with the PTX ISA 9.4 section it rests on, how it
// compares with PTX (equal, stricter: reports a race or unknown where
// PTX orders the pair, looser: orders a pair PTX leaves unordered), its
// status, and the test that witnesses it. Tests named Name/case are in
// this package; litmus cases are TestLachesisLitmus.
//
//   - Rule 1, program order (8.9.1). Equal. Holds.
//     TestCheck/two_warps_one_word.
//   - Rule 2, bar.sync, barrier.sync and bar.red (9.7.15.1) and
//     bar.warp.sync (9.7.15.2). Equal. Holds. Litmus
//     bar_sync_copy_after_barrier_read_by_other_warp,
//     bar_sync_two_iterations_without_second_head_barrier,
//     bar_warp_sync_read_before_barrier and their controls.
//   - Rule 2, a bar.warp.sync instance (each lane's kth execution)
//     completes when every lane of its mask has arrived, exited or is
//     not in the CTA, all with the same mask; lanes that use different
//     masks are a fault. PTX 9.7.15.2 is silent on exited lanes; this
//     is CUDA's __syncwarp contract: all non-exited threads named in
//     the mask must execute it with the same mask. Equal to CUDA.
//   - Rule 2, a counted barrier executes per warp, as if every thread
//     of an arriving warp arrived (9.7.15.1): an instance completes
//     when 32 times its arriving warps reaches the count, and one that
//     does not is a deadlock fault when every thread finishes its
//     path. Completion and the fault use this one rule. A thread count
//     that is not a multiple of 32 is a fault (9.7.15.1). A barrier
//     with no count, or a count equal to the CTA size, waits for every
//     thread that has not exited: stricter than per-warp counting for
//     a thread that leaves its warp's barrier. Fixed: an incomplete
//     bar.warp.sync was taken as complete, lanes running guarded syncs
//     in turn were counted as one lane, an incomplete barrier dropped
//     its tail with no fault, and an instance that per-warp counting
//     completes was dropped. TestCheckBarrierDeadlock; Lachesis
//     bar-warp-sync-mask-3-against-mask-7-same-live-lanes-hangs (race).
//   - Rule 3, a default arrive releases and a default wait acquires
//     (9.7.15.16.16, 9.7.15.16.19). Equal. Holds.
//     TestCheckOrdering/publish, publish_no_wait.
//   - Rule 3, a .relaxed arrive and a standalone expect_tx release
//     nothing (9.7.15.16.14, 9.7.15.16.16). Equal. Fixed: both were
//     releases. TestCheckOrdering/publish_relaxed_arrive,
//     carry_expect_tx_then_relaxed_arrive.
//   - Rule 3, a .relaxed wait acquires nothing (9.7.15.16.19). Equal.
//     Fixed: it was an acquire. TestCheckOrdering/publish_relaxed_wait.
//   - Rule 3, a relaxed wait then an acquire fence, and a release fence
//     then a relaxed update, are acquire and release patterns (8.8,
//     9.7.15.4); fence.sc, fence.acq_rel (the default) and membar are
//     both. Equal to PTX; looser than Lachesis D-RQ, which heads no
//     pattern with a relaxed query. Fixed: such kernels were unknown.
//     TestCheckOrdering/publish_relaxed_wait_fence, *_fence_sc, *_membar,
//     publish_relaxed_arrive_fence, publish_relaxed_both_fenced,
//     carry_relaxed_wait_fence; the negatives
//     publish_relaxed_wait_release_fence, *_fence_before_wait,
//     publish_relaxed_arrive_acquire_fence, *_fence_before_store.
//     A fence counts only in its own thread's program order:
//     publish_relaxed_wait_other_thread_fence,
//     publish_relaxed_arrive_other_thread_fence.
//   - A release fence then a bulk copy is a release pattern only when
//     the copy's write is strong (8.8). A copy with .relaxed or .release
//     is not modeled: unknown. A weak copy releases nothing: Equal.
//     TestCheckOrdering/carry_fence_before_weak_copy,
//     carry_fence_before_strong_copy.
//   - mbarrier object: every operation on an mbarrier happens before
//     its mbarrier.inval (9.7.15.16.13); an init of a valid object,
//     with no inval between, is a fault (9.7.15.16.12); a wait whose
//     phase the kernel's arrivals never complete, when every thread
//     finishes its path, is a deadlock fault. Equal. Fixed: inval was
//     ignored, re-init was unknown, and a blocked wait dropped its tail
//     silently. TestCheckMbarrierObject. Re-init after an inval is not
//     modeled: unknown.
//   - One-shot test_wait (9.7.15.16.19): true with .acquire is an
//     acquire pattern. Equal to PTX; looser than the Lachesis project
//     rule that a one-shot test_wait orders nothing (open fault 6).
//     The false branch is taken even when the phase has already
//     completed: stricter. Fixed: such kernels were unknown.
//     TestCheckMbarrierObject/oneshot_*; litmus
//     mbarrier_inval_after_oneshot_test_wait (proved),
//     mbarrier_inval_after_oneshot_relaxed_test_wait (race).
//     Two Lachesis litmus files expect a race that ptxdrf, following
//     PTX, proves absent, because the project rule (open fault 6)
//     takes a query outside a retry loop to order nothing:
//     open-faults/mbarrier-inval-after-oneshot-test-wait-races.litmus
//     (TestLachesisLitmus/mbarrier_inval_after_oneshot_test_wait) and
//     queries/try-wait-braced-selp-setp-no-retry-loop-bulk-read-bad.litmus
//     (try_wait_braced_selp_no_retry_loop), the bad neighbour of
//     try_wait_braced_selp_retry_loop.
//   - Retry loops through selp and setp, and inline-assembly
//     registers named without %. Equal. Fixed: such waits were
//     unknown. TestCheckOrdering/publish_selp_wait_warp, *_inverted,
//     *_wrong_polarity (unknown), publish_cutlass_wait; litmus
//     try_wait_braced_selp_retry_loop. A one-shot test run by more
//     than one thread, as in the fast path before a CUTLASS retry
//     loop, is unknown.
//   - fence.mbarrier_init and fences restricted to .shared::cluster
//     order nothing in one CTA (9.7.15.4). Stricter, at worst.
//   - Rule 3, relaxed updates and waits in a kernel with more than one
//     phase (8.8, 9.7.15.16.19). A wait counts phase k complete when a
//     wait that observed phase k or a later one happens before it:
//     completion is a property of the object, which a relaxed update
//     establishes as a release one does. Equal. Fixed: after a relaxed
//     phase 0 update, a parity 1 wait counted no completed phase,
//     returned at once and reported a false race.
//     TestCheckTwoPhase, with a negative for each missing fence and
//     for a parity 1 wait with no earlier wait (no_wait_p0). The check
//     that phase k+1's updates follow phase k's still uses the clocks,
//     which relaxed updates by different threads do not join: such a
//     kernel may be unknown, which is stricter.
//   - Rule 3, phases assigned by counting, then checked (9.7.15.16.5,
//     9.7.15.16.8). Argued, not proved (see below). Litmus
//     ring_empty_count_misses_one_consumer.
//   - Rule 4, a bulk copy's writes follow its issuer's earlier
//     instructions (8.9.1.1). Equal. Holds. TestCheckOrdering/ring.
//   - Rule 4, a complete_tx orders only the copy's own writes (8.9.1.1).
//     Equal. Fixed: it carried the issuer's clock.
//     TestCheckOrdering/carry_store_after_arrive.
//   - Rule 4, a tensor copy's bytes equal the issuer's expect_tx. An
//     assumption; open. Fixed: with the bytes unknown, a phase whose
//     arrivals all came before the copy never completed, so every
//     wait on a tensor copy blocked and the waiter's later accesses
//     were silently dropped. TestCheckOrdering/carry_tensor,
//     carry_tensor_store_after_arrive.
//   - Rule 4, a tensor copy's extent (its tensor-map box) is unknown
//     beyond its first byte: unknown, with that reason. Fixed: a pair
//     at the first byte was unknown too. TestCheckOrdering/
//     carry_tensor_no_wait_first_byte, carry_tensor_no_wait_later_byte;
//     litmus tensor_store_own_shared_write_no_proxy_fence (now race).
//   - Rule 5, a bulk store's reads complete at the issuer's wait_group
//     (9.7.10.28.6.2); after wait_group.read a generic write to the
//     source needs the issuer's fence.proxy.async (9.7.10.28.1.2, 8.6).
//     Stricter than the disputed reading (Lachesis D-RDF) that takes the
//     .read completion as the proxy crossing, and stricter than PTX in
//     requiring the issuer's fence. Fixed: wait_group.read was a
//     crossing. TestCheckOrdering/store_read_wait_overwrite,
//     store_read_wait_sibling_overwrite, store_read_wait_fence_overwrite,
//     store_fence_before_read_wait_overwrite, store_full_wait_overwrite;
//     TestCheck/store_tile, store_tile_fence_after_wait.
//   - Rule 6, a generic access before a conflicting async access needs
//     a fence.proxy.async on the happens-before path between them, by
//     any thread: a proxy fence's effect composes with the other
//     synchronization (8.6, 9.7.15.4). Equal. Fixed twice: it needed
//     only happens-before, then it needed the generic access's own
//     thread to fence, which was stricter. TestCheck/store_tile_no_fence,
//     TestCheckOrdering/ring_reader_unfenced, TestCheck/ring_unroll3;
//     litmus warp_restore_lane0_bulk_store_no_proxy_fence,
//     ring_reader_unfenced_arrive_refill,
//     ring_issuer_proxy_fence_after_bar_sync (proved; race before),
//     ring_issuer_proxy_fence_before_bar_sync,
//     ring_reader_proxy_fence_before_read.
//   - Rule 6, fence.proxy.async.global orders global memory only
//     (9.7.15.4): it is no proxy fence for shared memory. Equal. Fixed:
//     any fence.proxy.async counted. Litmus
//     proxy_fence_global_misses_st_shared,
//     proxy_fence_shared_covers_st_shared.
//   - Rule 6, an async write needs no proxy fence before a generic access
//     after its observed completion (9.7.10.28.1.2). Equal. Holds. Litmus
//     fill_other_warp_default_wait_loop.
//   - Atomics and acquire, release, relaxed or volatile accesses (8.8).
//     Not modeled: stricter, unordered pairs are unknown. A fence alone
//     orders nothing: TestCheckOrdering/publish_fence_no_barrier.
//
// [CheckTileHandoff] checks paths, not values, over a producer and a
// consumer entry. It takes MinScope as the scope in which the other side
// may run, so its rules equal PTX's when the other side may be anywhere
// in MinScope and are stricter when it is nearer:
//
//   - Release: a release operation of at least MinScope, or a release
//     fence of at least MinScope on every path from the tile stores
//     followed by a strong signal (relaxed, release, volatile, or an
//     atom or red) of at least MinScope (8.7, 8.8). An atom or red
//     without .scope is .gpu (9.7.15.5, 9.7.15.6), as a release or
//     acquire too, and a volatile access is .relaxed.sys (8.4.2).
//     Equal, given MinScope. Fixed: a weak or narrower signal after
//     the fence was accepted; an unscoped atom.release or
//     atom.acquire was taken as unscoped.
//     TestCheckTileHandoffMutations/M1_prod_weak_signal_fence,
//     M2_prod_cta_signal_gpu_fence.
//   - Acquire: an acquire operation of at least MinScope, or a strong
//     poll of at least MinScope followed on every path to the tile
//     loads by an acquire fence of at least MinScope (8.7, 8.8, 8.9.2).
//     Equal, given MinScope. Fixed: a volatile poll with a fence was
//     reported, and a weak or narrower poll with one was accepted.
//     TestCheckTileHandoffValid/P2_C2_volatile_poll;
//     TestCheckTileHandoffMutations/M4_cons_volatile_poll,
//     M4_cons_weak_poll_fence, M2_cons_cta_poll_gpu_fence.
//   - Fences: a release fence is fence.release, fence.acq_rel (also
//     fence with no .sem), fence.sc or membar; an acquire fence is
//     fence.acquire, fence.acq_rel, fence.sc or membar (9.7.15.4).
//     Equal. Fixed: only fence.acq_rel and fence.sc counted.
//     TestCheckTileHandoffValid/P2_release_fence_C2,
//     P2_C2_acquire_fence, P2_default_fence_C2_default_fence;
//     TestCheckTileHandoffMutations/M1_prod_acquire_fence,
//     M4_cons_release_fence. Without SemParam, a plain relaxed store
//     is not inferred as the signal, so a fence.release then
//     st.relaxed producer reports no signal: stricter.
//   - A CTA barrier gathers the producer's stores before the signal and
//     broadcasts the consumer's acquire to its other threads (9.7.15.1,
//     8.9.5). It is bar.sync, barrier.sync or bar.red, unguarded, with
//     no thread count or a constant one covering the entry's .reqntid
//     or .maxntid. Stricter: a count equal to an unknown CTA size, or
//     a uniform guard, does not qualify. Fixed: bar.red did not count,
//     and any count or a data-dependent guard did.
//     TestCheckTileHandoffMutations/M3_*;
//     TestCheckTileHandoffForms/prod_bar_red*, prod_bar_sync_count_*.
//   - A single-lane consumer polls under a predicate set, on every
//     path, from %tid, %laneid or elect.sync alone. Stricter: a
//     predicate that also depends on data is not lane-selective. The
//     predicates must select some thread of a CTA of .reqntid or
//     .maxntid threads, or thread 0 when the entry declares neither;
//     evaluated exactly from the one definition reaching each use,
//     else the verdict is unknown. elect.sync over a full mask selects
//     a thread when it is the only predicate. Stricter. Fixed: a
//     predicate that selects no thread was accepted.
//     TestCheckTileHandoffForms/lane_*, data_*.
//   - A thread that polls executes its poll on every path to a tile
//     load: a data branch or a data guard may skip it. Fixed: a poll
//     skipped by a data branch, or under a data guard, counted.
//     TestCheckTileHandoffForms/waiter_*, all_*.
//   - A generic ld or st whose address is not traced to a parameter
//     may access the tile (6.4.1.1). In a consumer, before the poll,
//     between a poll and its acquire fence, or in a peer lane before
//     the broadcast, it makes the verdict unknown, also when it is the
//     only load. In a producer, a generic st after the signal does
//     too. Stricter. TestCheckTileHandoffForms/gen_*, prod_gen_st_*.
//   - With DataParam set, an atom or red on it is a tile access: a
//     write in the producer and a read in the consumer, never a signal
//     or a poll. Fixed: a producer that wrote the tile only by red was
//     vacuous, and a consumer atom on the tile before its poll was
//     proved. TestCheckTileHandoffForms/prod_red_*, prod_atom_data,
//     cons_atom_data_before_poll.
//   - A tile load through ld.global.nc races: "The memory consistency
//     model does not apply to texture (including ld.global.nc) and
//     surface accesses" (8.1), so no acquire orders it after the
//     producer's stores, and it may be cached "in non-coherent
//     read-only cache" (9.7.9.9). Stricter. Fixed: it was proved.
//     TestCheckTileHandoffForms/cons_nc_*.
//   - An async-proxy global store needs fence.proxy.async.global before
//     the signal (8.6). Equal. Holds.
//     TestCheckTileHandoffMutations/M7_*.
//   - Paths are CFG paths, feasible or not, except as the rules below
//     decide branches. On the paths from a poll to a tile load that
//     the acquire fence checks follow, only a bar.red.and or bar.red.or
//     the polling thread settles from its own input on those paths is
//     decided, with the branches whose predicate then has one value in
//     every thread; no branch is decided for the polling thread alone,
//     and no poll value is assumed. Stricter. Fixed: a volatile poll
//     fenced on its success path only was a race though bar.red.or
//     skipped the load on the unfenced abort path.
//     TestCheckTileHandoffForms/vol_*.
//   - A tile load follows a poll that read a value other than the
//     semaphore's initial one, HandoffOptions.SemInit (default 0,
//     assumed and not checked): a release synchronizes with an acquire
//     only when the acquire reads the value it wrote or a later one
//     (8.9.4, 8.9.5). Paths are followed with every poll reading the
//     initial value; a branch or guard is decided only by an unguarded
//     setp that compares one poll's value, with no definition between,
//     against an immediate, a register the lane evaluator computes to
//     one value from a single reaching definition of each register it
//     reads, or (for an unsigned comparison with initial value 0) a
//     register whose one definition ORs in a nonzero immediate. Any
//     other branch goes either way. A load so reached is unknown
//     (no-wait). In a single-lane consumer each polling thread is
//     followed along its own lane arms, a barrier is passed only when
//     every polling thread reaches it, and a thread that can exit holds
//     no barrier: an exited thread is not waited for (9.7.12.6 ret,
//     9.7.12.7 exit, 9.7.13.1 barrier; read in PTX ISA 9.1). A trap is
//     taken as an exit and nothing more: "Abort execution and generate
//     an interrupt to the host CPU" (9.7.19.4). A full-CTA, unguarded
//     bar.red.or.pred or bar.red.and.pred is decided when the followed
//     thread's input is evaluated exactly on every path it takes to the
//     barrier: true settles .or, false settles .and, and the result is
//     every thread's (9.7.13.1). bar.red.popc, a partial count, or an
//     input not evaluated exactly is not decided. A value is evaluated
//     on the followed thread's paths as the set of values the
//     definitions met walking back from the use give: each must be
//     unguarded and be a decided bar.red result, a predicate the lane
//     evaluator computes exactly (in every thread only when the entry
//     declares its thread count), a mov of an immediate or of a value
//     so evaluated, a selp of such values, or an integer setp with no
//     combining predicate of such values or of a register with itself;
//     a path with no definition leaves it unevaluated. A branch whose
//     predicate has one value is decided for that thread alone. After
//     the barrier, a predicate whose one reaching definition is a
//     decided bar.red result, or a mov, selp or setp of immediates and
//     values so found, has that value in every thread. Stricter.
//     Fixed: one acquire read with no wait loop, or a loop that exits
//     on the initial value, counted as a wait; so did a spin whose
//     abort path exits while the other threads pass the barrier; with
//     no thread count declared, a bar.red input evaluated in thread 0
//     was taken as every thread's.
//     TestCheckTileHandoffForms/wait_*, go_*, abort_*, flag_*,
//     all_red_or_*; TestLachesisHandoff rows with kind no-wait.
//   - The two sides use one semaphore: when both address it through a
//     .global symbol, the names match (a symbol is identified by name
//     across the two modules, as when they are linked), and constant
//     offsets give overlapping bytes. Fixed: symbols were not
//     compared, and a mov of a symbol lost its origin.
//     TestCheckTileHandoffForms/sem_symbol_*, sem_offset_*.
//   - Each other access to the semaphore, keyed by the signals' and
//     the tested polls' base and offset, is strong and of at least
//     MinScope; else the pair races (8.7.1, 8.4.2). Fixed: not
//     checked. TestCheckTileHandoffForms/sem_weak_*, sem_cta_store,
//     sem_cons_red; TestLachesisHandoff/memory/poll-failed-weak-store-races,
//     relaxed-cta-flag-store-gpu-atomic-relay-gpu-load-stale-data.
//   - Not checked: a producer's strong, non-release write of a value
//     other than SemInit to the semaphore when SemParam is unset (it is
//     not taken for a signal, and a poll that reads it synchronizes
//     with nothing); the value a signal writes.
//
// # Where a mechanized proof would be needed
//
// Four steps are argued, not proved: that exploring groups and forking
// on uniform conditions covers every execution of the unit; that the
// phase assignment, once its checks pass, holds in every execution (an
// induction on execution order); that the vector-clock closure
// computes the transitive happens-before relation; and that the base
// and step of barrier induction cover every pair of a loop (Loops). The Lean statements
// in nvidia/x/isa/ptxsync/lean cover mbarrier lifetime and publication
// for straight-line idioms, not these.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package ptxdrf
