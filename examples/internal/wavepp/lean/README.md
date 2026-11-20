# wavepp/lean

A Lean 4 model of WavePP multi-stage prefix-cache admission
(`examples/internal/wavepp`) and kernel-checked proofs of monotone endpoint
reconciliation and the escrow-covers-admitted invariant. Core Lean only (no
Mathlib). Toolchain: `leanprover/lean4:v4.35.0`.

Claims about the Lean model are **PROVED** in Lean; claims tying the model to
the Go implementation are **MODELED + TESTED** via 434 differential vectors
(`TestWavePPLeanGolden`, `TestWavePPLeanLive`) and 18 AST function source pins
(`TestWavePPLeanPins`).

## Files

| File | Contents |
|---|---|
| `WavePP/Reconcile.lean` | `suffixBlocks`, `maxReuseBlocks`, `reconcileStep`, `reconcile`, termination and fixed-point theorems |
| `WavePP/Model.lean` | Multi-stage state (`StageState`, `SystemState`), 2-phase victim substitution, `admit`, `materializeStage`, `cancel`, `finish`, `evictStage`, `evictTree` |
| `WavePP/Escrow.lean` | `StageGood`, `SystemGood`, `stageGood_escrow_covers_admitted`, preservation theorems for every operation, `good_run`, `escrow_covers_admitted_run`, `drained_no_leaked_pins` |
| `WavePP/Witness.lean` | `decide`-checked witnesses (multi-round reconciliation, worst-case `B_max + 1`, substitution + reuse, `evictTree` victim conversion, mid-wave cancel) |
| `WavePP/Pins.lean` | `#guard_msgs` locks on theorem statements and transitive axioms |
| `WavePPTrace.lean` | `wavepptrace` executable for differential testing against Go |
| `pins.txt` | AST SHA-256[:8] pins of the 18 mirrored Go functions |
| `mutations.tsv` | 6 Lean model mutations (all 6 break proofs/witnesses) |
| `testdata/vectors.golden` | Checked-in Lean outputs for the 434-vector corpus |
| `testdata/vectors.sha256` | SHA-256 of the deterministic vector corpus |
| `.lean-audit/statements.lock` | Kernel-audited statement lock across all 102 theorems |

## What is proved

| Claim | Theorem | Label |
|---|---|---|
| Monotone reconciliation terminates in `≤ B_max + 1` rounds (`≤ min(e0, B_max) + 1`) | `reconcile_rounds_le`, `reconcile_rounds_le_start_succ` | **PROVED** (Lean model) / **MODELED + TESTED** (Go) |
| Converged endpoint `e*` is `≤` every stage's `e_s` (initial and converged rounds) and equals every stage's `e_s` when reports are bounded | `reconcile_le_stages`, `reconcile_exact_agreement` | **PROVED** / **MODELED + TESTED** |
| When stage-min is monotone, `e*` is the greatest fixed point `≤ min(e0, B_max)` | `reconcile_greatest_fixed_point` | **PROVED** / **MODELED + TESTED** |
| Trimming endpoint `e → e' ≤ e` increases `N_suf` by exactly `e - e'` | `suffixBlocks_trim_diff` | **PROVED** / **MODELED + TESTED** |
| Phase 1 of victim substitution (`substituteAcquire`, acquiring `v'` before releasing `v`) keeps coverage at `N_suf + 1` above `floor` | `substituteAcquire_preserves_coverage` | **PROVED** / **MODELED + TESTED** |
| Every operation (`init`, `substitute`, `admit`, `materializeStage`, `cancel`, `finish`, `evictStage`, `evictTree`) preserves `SystemGood` and `floor + Σ N_suf(r, e_r) ≤ freeBlocks + \|victims\|` | `good_init`, `substituteOne_preserves_stageGood`, `admit_preserves_good`, `materialize_preserves_good`, `cancel_preserves_good`, `finish_preserves_good`, `evictStage_preserves_good`, `evictTree_preserves_good`, `good_run`, `escrow_covers_admitted_run` | **PROVED** / **MODELED + TESTED** |
| Admitted unmaterialized requests never OOM on `materializeStage` | `materialize_never_oom` | **PROVED** / **MODELED + TESTED** |
| Drained state (`reqs = []`) has empty `escrows` and `leases` on every stage | `drained_no_leaked_pins` | **PROVED** / **MODELED + TESTED** |

## Trust base (axiom audit)

From `lean-audit.sh -lock .lean-audit/statements.lock -all`:

```text
lean-audit: PASS
  72 Quot.sound,propext
  16 propext
  11 Classical.choice,Quot.sound,propext
   3 -
 102 theorems total
```

Zero `sorryAx`, zero user axioms, zero `native_decide`, zero `bv_decide`, zero
`implemented_by`. Every witness in `Witness.lean` is checked by the kernel via
`decide`.

## Lean model mutations (`mutations.tsv`)

| Mutation | Result | Caught in |
|---|---|---|
| `L1-no-reconcile-min` | KILLED | `WavePP/Reconcile.lean` (`minList_le_acc`) |
| `L2-sub-skip-floor-recheck` | KILLED | `WavePP/Escrow.lean` (`substituteOne_preserves_stageGood`) |
| `L3-admit-no-escrow` | KILLED | `WavePP/Escrow.lean` (`admit_preserves_good`) |
| `L4-evict-tree-no-convert` | KILLED | `WavePP/Escrow.lean` (`evictTree_preserves_good`) |
| `L5-cancel-leaks-lease` | KILLED | `WavePP/Witness.lean` (`witness_cancel_mid_wave`) |
| `L6-evict-stage-ignores-lease` | KILLED | `WavePP/Escrow.lean` (`evictStage_preserves_good`) |

## Reproduce

```sh
cd examples/internal/wavepp/lean
lake build
lean-audit.sh -lock .lean-audit/statements.lock -all

cd ..
go test -v -race .
WAVEPP_RUN_MUTANTS=1 go test -v -run TestRunPlantedMutants .
```
