import WavePP.Reconcile
import WavePP.Escrow
import WavePP.Witness

/-!
# Pins

Locks the exact statement and axiom set of every cited theorem with `#guard_msgs`.
Changing any theorem's statement or introducing a non-standard axiom fails `lake build`.
-/

namespace WavePP

/-- info: reconcile_rounds_le : ∀ (bMax e0 : Nat) (reports : Nat → List Nat), (reconcile bMax e0 reports).snd ≤ bMax + 1 -/
#guard_msgs in #check @reconcile_rounds_le

/-- info: 'WavePP.reconcile_rounds_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms reconcile_rounds_le

/-- info: reconcile_le_stages : ∀ (bMax e0 : Nat) (reports : Nat → List Nat),
  have eStar := (reconcile bMax e0 reports).fst;
  (∀ (s : Nat), s ∈ reports eStar → eStar ≤ s) ∧ ∀ (s : Nat), s ∈ reports (e0.min bMax) → eStar ≤ s -/
#guard_msgs in #check @reconcile_le_stages

/-- info: 'WavePP.reconcile_le_stages' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms reconcile_le_stages

/-- info: reconcile_exact_agreement : ∀ (bMax e0 : Nat) (reports : Nat → List Nat),
  (∀ (e s : Nat), s ∈ reports e → s ≤ e) →
    have eStar := (reconcile bMax e0 reports).fst;
    ∀ (s : Nat), s ∈ reports eStar → s = eStar -/
#guard_msgs in #check @reconcile_exact_agreement

/-- info: 'WavePP.reconcile_exact_agreement' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms reconcile_exact_agreement

/-- info: reconcile_greatest_fixed_point : ∀ (bMax e0 x : Nat) (reports : Nat → List Nat),
  (∀ (a b : Nat), a ≤ b → minList a (reports a) ≤ minList b (reports b)) →
    minList x (reports x) = x → x ≤ e0.min bMax → x ≤ (reconcile bMax e0 reports).fst -/
#guard_msgs in #check @reconcile_greatest_fixed_point

/-- info: 'WavePP.reconcile_greatest_fixed_point' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms reconcile_greatest_fixed_point

/-- info: @suffixBlocks_trim_diff : ∀ {T e e' B : Nat},
  B > 0 → e' ≤ e → e * B < T → suffixBlocks T e' B = suffixBlocks T e B + (e - e') -/
#guard_msgs in #check @suffixBlocks_trim_diff

/-- info: 'WavePP.suffixBlocks_trim_diff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms suffixBlocks_trim_diff

/-- info: @stageGood_escrow_covers_admitted : ∀ {B : Nat} {reqs : List Req} {s : Nat} {st : StageState},
  StageGood B reqs s st → st.floor + sumAdmittedSuffix B reqs s ≤ st.freeBlocks + (allVictims st.escrows).length -/
#guard_msgs in #check @stageGood_escrow_covers_admitted

/-- info: 'WavePP.stageGood_escrow_covers_admitted' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms stageGood_escrow_covers_admitted

/-- info: @substituteAcquire_preserves_coverage : ∀ {B s : Nat} {reqs : List Req} {st st1 : StageState} {ownerId : Nat}
  {exclude : List Nat},
  StageGood B reqs s st →
    ownerId ∈ List.map (fun x => x.reqId) st.escrows →
      substituteAcquire st ownerId exclude = some st1 →
        st1.floor + sumFreeEscrow st1.escrows ≤ st1.freeBlocks ∧
          sumEscrowTotal st1.escrows = sumAdmittedSuffix B reqs s + 1 ∧
            st1.floor + sumAdmittedSuffix B reqs s + 1 ≤ st1.freeBlocks + (allVictims st1.escrows).length ∧
              (allVictims st1.escrows).Nodup ∧
                ∀ (v : Nat),
                  v ∈ allVictims st1.escrows → v ∈ st1.cached ∧ ¬v ∈ allLeased st1.leases ∧ ¬v ∈ allSeqShared st1.seqs -/
#guard_msgs in #check @substituteAcquire_preserves_coverage

/-- info: 'WavePP.substituteAcquire_preserves_coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms substituteAcquire_preserves_coverage

/-- info: @materialize_never_oom : ∀ {B s : Nat} {reqs : List Req} {st : StageState} {e : EscrowEntry},
  StageGood B reqs s st → e ∈ st.escrows → e.freeCount + e.victims.length ≤ st.freeBlocks + e.victims.length -/
#guard_msgs in #check @materialize_never_oom

/-- info: 'WavePP.materialize_never_oom' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms materialize_never_oom

/-- info: good_run : ∀ (B : Nat),
  B > 0 →
    ∀ (caps : List (Nat × Nat)),
      (∀ (c : Nat × Nat), c ∈ caps → c.snd ≤ c.fst) →
        ∀ (evs : List Event), SystemGood (runEvents (SystemState.init B caps) evs) -/
#guard_msgs in #check @good_run

/-- info: 'WavePP.good_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms good_run

/-- info: escrow_covers_admitted_run : ∀ (B : Nat),
  B > 0 →
    ∀ (caps : List (Nat × Nat)),
      (∀ (c : Nat × Nat), c ∈ caps → c.snd ≤ c.fst) →
        ∀ (evs : List Event),
          have σ := runEvents (SystemState.init B caps) evs;
          ∀ (i : Nat) (h : i < σ.stages.length),
            σ.stages[i].floor + sumAdmittedSuffix σ.blockSize σ.reqs i ≤
              σ.stages[i].freeBlocks + (allVictims σ.stages[i].escrows).length -/
#guard_msgs in #check @escrow_covers_admitted_run

/-- info: 'WavePP.escrow_covers_admitted_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms escrow_covers_admitted_run

/-- info: @drained_no_leaked_pins : ∀ {σ : SystemState},
  SystemGood σ → σ.reqs = [] → ∀ (i : Nat) (h : i < σ.stages.length), σ.stages[i].escrows = [] ∧ σ.stages[i].leases = [] -/
#guard_msgs in #check @drained_no_leaked_pins

/-- info: 'WavePP.drained_no_leaked_pins' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms drained_no_leaked_pins

/-- info: witness_multi_round_reconcile : (reconcile 6 6 fun e => [e / 2 * 2, Nat.min 3 (e / 3 * 3)]) = (0, 4) -/
#guard_msgs in #check @witness_multi_round_reconcile

/-- info: 'WavePP.witness_multi_round_reconcile' does not depend on any axioms -/
#guard_msgs in #print axioms witness_multi_round_reconcile

/-- info: witness_substitution_and_reuse : have σ0 := SystemState.init 4 [(7, 0), (6, 0)];
have σEnd := runEvents σ0 witnessTrace;
σEnd.reqs = [] ∧ List.map (fun st => st.escrows.isEmpty && st.leases.isEmpty) σEnd.stages = [true, true] -/
#guard_msgs in #check @witness_substitution_and_reuse

/-- info: 'WavePP.witness_substitution_and_reuse' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms witness_substitution_and_reuse

end WavePP
