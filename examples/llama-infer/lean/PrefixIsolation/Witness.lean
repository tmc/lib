import PrefixIsolation.Model

/-!
# Witnesses

Each hypothesis of the headline theorems is needed, they are not vacuous,
and the checks the proofs rely on matter: on each guard trace, dropping the
check named lets a request reuse rows that are not its own. Every trace
here is checked by the kernel (`decide`); none of it depends on the proofs,
so a model mutation that breaks a guard is a semantic kill.
-/

namespace PrefixIsolation

/-- A first prefill chunk that reuses `[0, start)` and finds a row not computed
from its own tokens. -/
def Violates (cfg : Config) (nslots capacity : Nat) (evs : List Event) (parts : List Part) : Prop :=
  let σ := run cfg (State.init nslots capacity) evs
  let (d, pls) := restored cfg σ parts
  ∃ pl ∈ pls, pl.isFirst = true ∧ ∃ j, j < pl.start ∧ d.kv pl.slot j ≠ .row (pl.seq.take (j + 1))

instance (cfg : Config) (nslots capacity : Nat) (evs : List Event) (parts : List Part) :
    Decidable (Violates cfg nslots capacity evs parts) := by
  unfold Violates; infer_instance

/-- `Reuses cfg … path`: some first chunk reuses rows, in place (`pool = false`)
or restored from the pool (`pool = true`). -/
def Reuses (cfg : Config) (nslots capacity : Nat) (evs : List Event) (parts : List Part) (pool : Bool) : Prop :=
  let pls := (restored cfg (run cfg (State.init nslots capacity) evs) parts).2
  ∃ pl ∈ pls, pl.isFirst = true ∧ 0 < pl.start ∧ pl.restores.isEmpty = !pool

instance (cfg : Config) (nslots capacity : Nat) (evs : List Event) (parts : List Part) (pool : Bool) :
    Decidable (Reuses cfg nslots capacity evs parts pool) := by
  unfold Reuses; infer_instance

/-- With the reuse mutant, a slot reused after another prompt's commit holds
that prompt's rows. -/
theorem trust_violates :
    Violates { B := 2, trust := true } 1 0
      [.admit 1 [1, 2, 3, 4, 5] [] true, .step [.prompt 1 100 true true] .ok, .release 1,
       .admit 2 [9, 9, 9, 9, 9] [] true]
      [.prompt 2 100 true true] := by decide

/-- Without the reset after a failed store flush, the pool serves a block
whose copy never ran. -/
theorem noFlushReset_violates :
    Violates { B := 2, flushReset := false } 2 2
      [.admit 1 [1, 2, 3] [7] true, .step [.prompt 1 100 true true] .failStore,
       .admit 2 [1, 2, 3] [7] true]
      [.prompt 2 100 true true] := by decide

/-- The honest configuration reuses rows in place. -/
theorem honest_reuses_slot :
    Reuses { B := 2 } 1 0
      [.admit 1 [1, 2, 3, 4, 5] [] true, .step [.prompt 1 100 true true] .ok, .release 1,
       .admit 2 [1, 2, 3, 4, 9] [] true]
      [.prompt 2 100 true true] false := by decide

/-- The honest configuration restores rows from the pool. -/
theorem honest_reuses_pool :
    Reuses { B := 2 } 2 2
      [.admit 1 [1, 2, 3] [7] true, .step [.prompt 1 100 true true] .ok,
       .admit 2 [1, 2, 3] [7] true]
      [.prompt 2 100 true true] true := by decide

/-! ## Guards: traces on which each check of the honest model is load-bearing -/

/-- The slot ledger's token comparison: the trace of `trust_violates`. -/
theorem guard_slot_tokens :
    ¬Violates { B := 2 } 1 0
      [.admit 1 [1, 2, 3, 4, 5] [] true, .step [.prompt 1 100 true true] .ok, .release 1,
       .admit 2 [9, 9, 9, 9, 9] [] true]
      [.prompt 2 100 true true] := by decide

/-- The block tokens check: a hash collision between two prompts' first blocks. -/
theorem guard_tokens :
    ¬Violates { B := 2 } 2 2
      [.admit 1 [1, 2, 3] [7] true, .step [.prompt 1 100 true true] .ok,
       .admit 2 [5, 6, 3] [7] true]
      [.prompt 2 100 true true] := by decide

/-- The lineage check: a block whose parent's pool slot was reused by a
colliding block of another prompt. -/
theorem guard_lineage :
    ¬Violates { B := 2 } 3 2
      [.admit 1 [1, 2, 3, 4, 5] [7, 8] true, .step [.prompt 1 100 true true] .ok,
       .admit 2 [9, 9, 3, 4, 5] [7, 8] true, .step [.prompt 2 100 true true] .ok,
       .admit 3 [9, 9, 3, 4, 5] [7, 8] true]
      [.prompt 3 100 true true] := by decide

/-- finish invalidates the slots of a failed step. -/
theorem guard_fail_invalidates :
    ¬Violates { B := 2 } 1 0
      [.admit 1 [1, 2, 3, 4, 5] [] true, .step [.prompt 1 100 true true] .ok, .release 1,
       .admit 2 [1, 2, 3, 4, 5] [] true, .step [.prompt 2 100 true true] .failCompute, .release 2,
       .admit 3 [1, 2, 3, 4, 5] [] true]
      [.prompt 3 100 true true] := by decide

/-- finish commits a prompt only after its last chunk. -/
theorem guard_commit_last :
    ¬Violates { B := 2 } 1 0
      [.admit 1 [1, 2, 3, 4, 5] [] true, .step [.prompt 1 2 true true] .ok, .release 1,
       .admit 2 [1, 2, 3, 4, 5] [] true]
      [.prompt 2 100 true true] := by decide

/-- abortPrefixStep resets the pool when a restore fails with stores pending. -/
theorem guard_abort_reset :
    ¬Violates { B := 2 } 2 2
      [.admit 1 [1, 2, 3] [7] true, .step [.prompt 1 100 true true] .failRestore,
       .admit 2 [1, 2, 3] [7] true]
      [.prompt 2 100 true true] := by decide

end PrefixIsolation
