# servecert/lean

Lean 4 models of two Go state machines, with proofs about them. The project
uses only Lean core (no Mathlib). Toolchain: `leanprover/lean4:v4.35.0`.

The theorems are about hand-written Lean models, not about the Go code.
The allocator model is **MODELED + TESTED**: TestKVModel in
../model_test.go replays `testdata/kv.trace` through `cudakv.BlockAllocator`
and compares every state with `testdata/kv.golden`, which `lake exe kvtrace`
prints. Restoring the old Release check, or taking from the front of the
free list, makes it fail. The Context model is **MODELED** only: its Go
Release blocks rather than reporting a wait, and destroys through the
driver, so `testdata/ctx.golden` has no Go replay here.

## Models

`ServeCert/Kv.lean` models `cudakv.BlockAllocator` (nvidia/x/cudakv/blocks.go)
with the per-block Retain count `retained`: `AllocSequence`, `AppendToken`,
`FreeSequence`, `Retain`, `Release`, `take` and `drop`. The model keeps Go's
error conditions and their order, the LIFO free list (`freeRev` is Go's
`free` reversed), Release's per-occurrence count against `retained` with
all-or-nothing refusal, and Retain's check-all-then-increment. Holder counts
are `Int`, as in Go. `retained` is a `Nat`: Release decrements it only after
checking that it covers every occurrence, so Go's value is never negative.
AppendToken includes the ValidateSequence checks that remain with no
suspension: table length and in-range, held, distinct blocks.

`ServeCert/KvOld.lean` is the same model before the fix. In it, Release
checked occurrences against `holders` and `held` refused only
`holders == 0`. `ret` is a ghost count of Retain holds.

`ServeCert/Ctx.lean` models the use count of `cuda.Context`
(nvidia/x/cuda/context.go, after 406668ecd). Each critical section under `mu`
is one atomic step, and threads run nested `Run` and `Release` programs
interleaved. The same file models the RWMutex version that 406668ecd
replaced.

## Results

Before the fix, Release broke the conservation invariant
(`KvOldProofs.lean`). `release_breaks_inv` gives the counterexample: on a
one-block pool, call `alloc 1 1` and then `release 0`. Release succeeds,
block 0 goes back on the free list, and sequence 1 still lists it.
`two_owners` shows that a following `alloc 2 1` gives the same block to a
second sequence. The Go code did the same on this input. Release counted
every holder of a block, including the one a sequence table holds. The Go
fix, made in the same change as this directory, adds `retained`, and Release
now gives back only Retain holds.

For the fixed model, `Inv` (`KvProofs.lean`) holds initially and is preserved
by every operation, ok or error. `Inv` says:

- each block's holders are its table occurrences plus `retained`;
- a block is free exactly when it has no holder;
- the free list has no duplicates;
- all blocks are in range;
- sequence ids are distinct;
- each table has `ceil(len / bs)` blocks.

| Theorem | Statement |
|---|---|
| `inv_init`, `inv_alloc`, `inv_append`, `inv_free`, `inv_retain`, `inv_release` | `Inv` holds initially and is preserved, ok or error |
| `table_not_free` | under `Inv`, a block in a live table is held and not on the free list |
| `table_capacity` | under `Inv`, `len(table) = ceil(len / bs)` |
| `take_fresh` | under `Inv`, `take` returns a block with no holders, no table occurrences and no Retains |
| `alloc_err`, `append_err`, `retain_err`, `release_err` | an error leaves the state unchanged |
| `release_accept`, `retain_accept`, `alloc_accept` | ok implies the check's condition; for Release, each block's occurrence count is at most `retained` |
| `release_ok_iff`, `retain_ok_iff`, `alloc_ok_iff` | ok exactly when the condition holds |
| `KvOld.release_breaks_inv`, `KvOld.inv_not_preserved_by_release`, `KvOld.two_owners` | the pre-fix counterexample |
| `destroy_needs_zero_users`, `users_eq_pending`, `destroy_no_active_run` | the destroy happens only with no Run in progress |
| `destroys_le_one`, `released_stable`, `released_no_acquire` | at most one destroy; once released, no acquire succeeds |
| `acquire_outcome` | acquire always steps, and it succeeds exactly when the context is not released, whatever any other thread is doing |
| `no_deadlock` | if no Run calls Release, no reachable state is stuck |
| `old_deadlocks` | the RWMutex model reaches a stuck state: a nested Run while Release waits |
| `new_same_point_progresses`, `new_scenario_completes`, `scenario_no_deadlock` | the use-count model makes progress in that same scenario |

`ServeCert/Pins.lean` pins the statement (`#check`) and the axioms
(`#print axioms`) of each theorem in the table. A changed statement or a new
axiom fails `lake build`.

## Trust base

From `lean-audit.sh -lock .lean-audit/statements.lock -all`, which reports
PASS. That run includes no sorry, no user axioms and no native computation.
Each theorem depends on some subset of `propext`, `Classical.choice` and
`Quot.sound`. The per-theorem lists are in `Pins.lean`. Beyond these axioms,
the trust base is the Lean kernel and the correspondence between the models
and the Go code.

## Executables and testdata

- `lake exe kvtrace < testdata/kv.trace` prints `testdata/kv.golden`, using
  the fixed model. The
  input format is `pool BS TOTAL`, `alloc SEQ TOKENS [B...]`, `append SEQ`,
  `free SEQ`, `retain B...` and `release B...`. Each op line prints
  `ok|err holders=h0,... nfree=N tables=SEQ:b,b;...`. A `pool` line resets
  the state, and `free` always prints `ok`.
- `lake exe kvgen 1 40` regenerates `testdata/kv.trace`. It chooses
  arguments with the pre-fix model, so the trace includes Releases of blocks
  that only a table holds.
- `lake exe ctxtrace < testdata/ctx.trace` prints `testdata/ctx.golden`. The
  input lines are `acquire`, `release` and `Release`, and a `ctx` line
  resets. Each step prints
  `ok|fail|wait users=N released=0|1 destroys=N`.
- `lake exe ctxgen 7 40` regenerates `testdata/ctx.trace`.

Lines starting with `#` produce no output.

`mutations.tsv` holds proof mutations for
`lean-mutate.sh -suite mutations.tsv -build ServeCert.KvProofs -build ServeCert.CtxProofs`.
It includes `rel-perm-old-holders`, which restores the pre-fix holders check.

## Out of scope

- Residency: `unavailable`, `suspended`, Suspend/Resume.
- Compaction, including how `ApplyCompaction` moves `retained`.
- The `admissionError` checks that Retain and Release now make; they pass
  for a valid pool.
- Allocation generations, except that AppendToken's ValidateSequence call
  passes.
- Integer overflow guards.
- The invalid-constructor path. The models assume `blockSize > 0` and
  `total >= 0`.
- Errors from `Close` and `PrimaryCtxRelease`: the destroy always succeeds.
- The `drained` channel. It only wakes Release, and the model's Release step
  is simply enabled once `users = 0`.
- Calling Release from inside a Run on the same context. The Go code waits
  forever in that case, and `no_deadlock` assumes it does not happen.
