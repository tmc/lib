# llama-infer/lean

A Lean 4 model of llama-infer's prefix reuse, and a proof that a request
reuses only KV rows computed from its own tokens. The project uses only Lean
core (no Mathlib). Toolchain: `leanprover/lean4:v4.35.0`.

The theorems are about a hand-written Lean model, not about the Go code. The
claim is **MODELED + TESTED**: the model is tied to the Go code by a
differential test and by source pins, not by translating the Go code.

## What is proved

`PrefixIsolation.reuse_isolated` (PrefixIsolation/Isolation.lean): for every
honest configuration (`trust = false`, `flushReset = true`; any block size;
any eviction choice that never returns a block the same store has pinned),
every number of slots and pool blocks, every trace of events from the
initial state, and every next step: when a plan reuses positions `[0, start)`
of its slot, in place or restored from the pool, row `j` of that slot holds
keys and values computed from exactly the request's tokens `[0, j]`.

`PrefixIsolation.attend_isolated`: in the same states, every prefill chunk
and decode row of the step, computed in order after the restores, attends
only to rows of its slot computed from its own sequence.

Both follow from `good_run` (Events.lean): every reachable state satisfies
the invariant `Good` (Step.lean). `Good` says that each valid pool block holds
the rows its recorded context describes, that each slot's ledger describes
its rows, that every live request's rows `[0, next)` are its own, and that
requests hold distinct ids and slots, disjoint from the free list.

Trust base, from `lean-audit.sh -all` (PASS, 186 theorems, statements
locked): every theorem depends on at most `propext`, `Classical.choice` and
`Quot.sound`. There is no `sorry`, no axiom, and no `native_decide` or
`bv_decide`; the traces in Witness.lean are checked by the kernel with
`decide`. Pins.lean fixes, with `#guard_msgs`, the statement and axioms of
each theorem cited here; adding a hypothesis or an axiom fails the build.

The proof does not use block hashes: it relies on the exact token check and
on the lineage check (parent slot and generation), so it holds whatever the
hashes are, colliding or not. The Go code makes the same checks
(`kv.PrefixBlockCache.MatchPrompt` and `StoreBlocks`).

## The model

PrefixIsolation/Model.lean, in the order serveLoop runs a step:

- the slot ledger, `serveSlotKV`: `prefix`, `selectFreeSlot`, `onAcquire`,
  `commitPrompt`, `invalidateSlot`, `reset`;
- the block pool, `kv.PrefixBlockCache`: `MatchPrompt`, `StoreBlocks`, the
  LRU choice of `allocSlotLocked` (proved never to return a pinned block),
  `Reset`;
- the serve step: admission (`acquireForPrompt`), the host loop with one
  part per request (`stepLocked`), `preparePromptPrefixLocked`,
  `queuePromptPrefixStores`, finish (`finishPrompt`, `abortPrefixStep`),
  `release`, cancellation, and `resetSlotKV`;
- the device as a ghost: every row of every slot and pool block holds a
  `Cell`, the tokens it was computed from or `junk`. The restores, the
  layer kernels and the store copies run in program order. A step can fail
  in the restores, the layer kernels, the store flush, or after the stores
  were launched; failed work leaves arbitrary values where it wrote.

Scope: one part per request per step, as serveLoop does. KV identity only:
positions, RoPE and numerics are not modeled. The device copies run in
program order on one stream, as servePrefixGPU's doc comment requires. The
host glue (serveLoop and the CUDA backend) is mirrored, not called: on darwin
it does not build, so the Go side of the tie is `isoServer` in
../prefix_isolation_test.go, which drives the real `serveSlotKV` and
`servePrefixCacheState`.

## What ties the model to the code

- **Differential test.** TestPrefixIsolationModel (../prefix_isolation_test.go)
  builds `prefixtrace` with lake and runs long-session traces through the Go
  code and the model, then compares every slot choice, match, restore,
  store, ledger and counter line on 10 long-session traces of 400 to 650
  lines. Four cut kv's block hashes to 8, 2 or 0 bits, so that hashes
  collide and the token and lineage checks reject resident blocks; with 0
  bits every block hash is equal. It skips only when lake is not on PATH;
  a failed lake build fails it. The examples module replaces go-iroh with
  ../../go-iroh, so a lib worktree needs a go-iroh checkout beside it (or a
  go.work) for the test to build at all.
- **Planted mutants.** Each must make the Go code differ from the model on
  some trace, and agree with the model's own copy of the mutant on every
  trace: `servePrefixReuseMutant` (`-trust`), `servePrefixCounterMutant`
  (`-inflate`), and `isoNoFlushReset` (`-noflushreset`), which plants in the
  mirrored glue the bug fixed by 1511e9dac7. Loosening the comparator to
  compare only lengths fails the test.
- **Source pins.** TestPrefixIsolationPins hashes the 14 Go functions the
  model and isoServer mirror (pins.txt); a change to any fails the test.
- **Eviction.** `lruPick` is proved never to return a pinned block.
  TestStoreBlocksKeepsPinned (nvidia/x/nn/kv) checks the Go code for every
  eviction order, including adversarial ones (TESTED).

## Counterexamples and guards

Witness.lean, all by `decide`:

- `trust_violates`: with the planted reuse mutant, a slot reused after
  another prompt's commit holds that prompt's rows.
- `noFlushReset_violates`: without a reset after a failed store flush (the
  Go code before 1511e9dac7), the pool serves a block whose copy never ran.
- `honest_reuses_slot`, `honest_reuses_pool`: the honest model reuses rows in
  place and from the pool, so the theorems are not vacuous.
- `guard_*`: traces on which dropping one check of the honest model lets a
  request reuse rows that are not its own.

## Mutations

mutations.tsv, run with `lean-mutate.sh -suite mutations.tsv -build T` in a
scratch copy. "Guards" builds only PrefixIsolation.Witness, which does not
depend on the proofs, so a kill there is semantic: some trace violates
isolation. "Proofs" builds everything. "Go tie" runs
TestPrefixIsolationModel with the mutated model.

| Mutation | Kind | Guards | Proofs | Go tie |
|---|---|---|---|---|
| P1 no-tokens: drop the block tokens check | permissive | killed (guard_tokens) | killed | killed (2-bit hashes) |
| P2 no-lineage: drop the parent lineage check | permissive | killed (guard_lineage) | killed | killed |
| P3 no-hash: drop the hash and parent hash checks | permissive | SURVIVED | killed | SURVIVED |
| P4 no-valid: match invalid entries | permissive | SURVIVED | killed | SURVIVED |
| P5 no-parent-gen: drop the parent generation check | permissive | killed (guard_lineage) | killed | killed |
| P6 slot-trust: reuse the ledger without comparing tokens | permissive | killed (guard_slot_tokens) | killed | killed |
| P7 no-abort-reset: never reset the pool on failure | permissive | killed (guard_abort_reset) | killed | killed |
| P8 commit-every-chunk: commit the ledger after any chunk | permissive | killed (guard_commit_last) | killed | killed |
| P9 keep-ledger-on-fail: keep slot ledgers after a failed step | permissive | killed (guard_fail_invalidates) | killed | killed |
| R1 no-slot-reuse: never reuse in place | restrictive | killed (honest_reuses_slot) | killed | killed |
| R2 no-pool-reuse: never restore from the pool | restrictive | killed (honest_reuses_pool) | killed | killed |

On the Go side: comparing only line counts kills the test (the planted
mutants then agree with the honest model); removing the pinned check from
`allocSlotLocked`'s eviction-order path fails TestStoreBlocksKeepsPinned;
reverting 1511e9dac7 fails TestPrefixStoreFlushErrorResetsPool.

P3 and P4 survive the guards and the Go tie. The hash checks are not needed
for isolation, given the token and lineage checks; for the validity check, no
trace was found on which matching an invalid entry breaks isolation (an
entry is invalidated only after its hash is removed from the index). Their
proof kills show only that the proofs take those conditions apart, not that
isolation needs them.

## Not covered

- The paged prefix cache (prefix_cache_paged.go, `LLAMA_INFER_PAGED_PREFIX=1`).
- Speculative decoding's rows, and any reuse outside serveLoop's step.
- A megakernel early abort or a sticky device fault after the store copies
  were launched, where the backend keeps serving after the error: the model's
  `failAfter` assumes the launched copies completed.
- The darwin (Metal) backend's prefix reuse.
- Whether the host glue matches the CUDA backend beyond the pinned functions.

## Running

```
lake build                           # model, proofs, pins, witnesses
lake exe prefixtrace < trace         # the model on a trace
go test -run TestPrefixIsolation ..  # the differential test and the pins
```

The statement lock and audit:
`~/.claude/skills/lean-proof-development/scripts/lean-audit.sh -lock .lean-audit/statements.lock -all`.
