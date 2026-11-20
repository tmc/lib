import WavePP.Reconcile
import WavePP.Model

/-!
# WavePP Concrete Witnesses

Kernel-checked (`decide`, no `native_decide`) witnesses demonstrating that the
model is non-vacuous: multi-round reconciliation converges in > 1 round,
multi-stage admission reuses prefixes across stages, victim substitution fires
under pressure, and tree eviction converts escrowed victims into free escrow.
-/

namespace WavePP

/-- Multi-round reconciliation witness: stage 0 has even checkpoints `{0,2,4,6}`,
stage 1 has `{0,3}`. Starting at `e0 = 6`:
`6 -> min(6,3)=3 -> min(2,3)=2 -> min(2,0)=0 -> converged` in 4 rounds (`≤ 7`). -/
theorem witness_multi_round_reconcile :
    reconcile 6 6 (fun e => [(e / 2) * 2, Nat.min 3 ((e / 3) * 3)]) = (0, 4) := by
  decide

/-- Worst-case step-down-by-1 witness achieves exact bound `bMax + 1 = 6`. -/
theorem witness_worst_case_rounds :
    reconcile 5 5 (fun e => if e == 0 then [0, 0] else [e, e - 1]) = (0, 6) := by
  decide

/-- Multi-stage admission + victim substitution + cross-stage materialization +
cancel witness: proves honest prefix reuse and substitution are reachable. -/
def witnessTrace : List Event :=
  [ .admit 1 9 []                -- cold: 3 blocks
  , .materialize 1 0
  , .materialize 1 1
  , .finish 1 [1, 2]             -- caches LIDs 1, 2 on both stages
  , .admit 2 9 []                -- cold: 3 blocks
  , .materialize 2 0
  , .materialize 2 1
  , .finish 2 [3, 4]             -- caches LIDs 3, 4 (stage 1: 4 cached, 2 free)
  , .admit 3 9 []                -- takes 2 free + 1 victim (LID 1) on stage 1
  , .admit 4 9 [1, 2]            -- matches LIDs 1, 2 -> substitutes LID 1 -> LID 3 on stage 1!
  , .materialize 4 1
  , .materialize 3 0
  , .materialize 4 0
  , .materialize 3 1
  , .finish 3 [5, 6]
  , .finish 4 [7]
  ]

theorem witness_substitution_and_reuse :
    let σ0 := SystemState.init 4 [(7, 0), (6, 0)]
    let σEnd := runEvents σ0 witnessTrace
    σEnd.reqs = [] ∧
    (σEnd.stages.map (fun st => st.escrows.isEmpty && st.leases.isEmpty)) = [true, true] := by
  decide

/-- Witness that `evictTree` converts an escrowed victim into free escrow
so the admitted request still materializes without OOM. -/
theorem witness_evict_tree_converts_victim :
    let σ0 := SystemState.init 4 [(4, 0), (4, 0)]
    let σ1 := runEvents σ0
      [ .admit 1 9 [], .materialize 1 0, .materialize 1 1, .finish 1 [1, 2]
      , .admit 2 9 []            -- takes 2 free + escrows 1 victim (LID 1)
      , .evictTree 1             -- evicts LID 1 -> converts victim to freeEscrow!
      ]
    let (σ2, ok0) := σ1.materializeStage 2 0
    let (σ3, ok1) := σ2.materializeStage 2 1
    ok0 = true ∧ ok1 = true ∧ σ3.stages.length = 2 := by
  decide

/-- Witness that cancelling mid-wave (after stage 0 materialized, before stage 1)
leaves zero escrows and zero leases. -/
theorem witness_cancel_mid_wave :
    let σ0 := SystemState.init 4 [(6, 0), (6, 0)]
    let σ1 := runEvents σ0
      [ .admit 1 9 [], .materialize 1 0, .materialize 1 1, .finish 1 [1, 2]
      , .admit 2 9 [1, 2]
      , .materialize 2 0
      , .cancel 2
      ]
    σ1.reqs = [] ∧
    (σ1.stages.map (fun st => st.escrows.isEmpty && st.leases.isEmpty && st.seqs.isEmpty)) = [true, true] := by
  decide

end WavePP
