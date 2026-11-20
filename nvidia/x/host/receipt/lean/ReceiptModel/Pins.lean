import ReceiptModel.Proofs

/-!
# Pins

Each theorem the trust statement cites is pinned twice: its statement
(`#check`) and its axioms (`#print axioms`). A changed hypothesis or a new
axiom dependency fails the build. Regenerate by copying the real output;
never type it by hand.
-/

open ReceiptModel

/-- info: @agree_binary_digests : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs → i.r.baseline.sha256 = i.baseDigest ∧ i.r.candidate.sha256 = i.candDigest -/
#guard_msgs in #check @ReceiptModel.agree_binary_digests

/-- info: 'ReceiptModel.agree_binary_digests' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_binary_digests

/-- info: @agree_gate_digests : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs →
    ∀ (c : Check),
      c ∈ i.r.checks →
        (c.name = "static-contract" → c.definitionDigest = i.gate.static) ∧
          (c.name = "device-parity" → c.definitionDigest = i.gate.parity) ∧
            (c.name = "paired-timing" → c.definitionDigest = i.gate.timing) -/
#guard_msgs in #check @ReceiptModel.agree_gate_digests

/-- info: 'ReceiptModel.agree_gate_digests' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_gate_digests

/-- info: @agree_valid : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs → valid i.r i.createdAtOK = true -/
#guard_msgs in #check @ReceiptModel.agree_valid

/-- info: 'ReceiptModel.agree_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_valid

/-- info: @agree_timing_consistent : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs → ∀ {t : Timing}, i.r.timing = some t → TimingSpec t -/
#guard_msgs in #check @ReceiptModel.agree_timing_consistent

/-- info: 'ReceiptModel.agree_timing_consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_timing_consistent

/-- info: @agree_correctness_consistent : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs → ∀ {c : Correctness}, i.r.correctness = some c → CorrectnessSpec c -/
#guard_msgs in #check @ReceiptModel.agree_correctness_consistent

/-- info: 'ReceiptModel.agree_correctness_consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_correctness_consistent

/-- info: @agree_claims_have_checks : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs →
    (i.r.timing.isSome = true → listed i.r "paired-timing" = true) ∧
      (i.r.correctness.isSome = true → listed i.r "device-parity" = true) -/
#guard_msgs in #check @ReceiptModel.agree_claims_have_checks

/-- info: 'ReceiptModel.agree_claims_have_checks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_claims_have_checks

/-- info: @agree_assumptions : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs →
    ∀ (a : String × Int),
      a ∈ i.r.baseline.launch.assumes ++ i.r.candidate.launch.assumes →
        (∀ (t : Timing), i.r.timing = some t → t.n % a.snd = 0) ∧
          ∀ (c : Correctness), i.r.correctness = some c → c.n % a.snd = 0 -/
#guard_msgs in #check @ReceiptModel.agree_assumptions

/-- info: 'ReceiptModel.agree_assumptions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_assumptions

/-- info: @inconsistent_timing_rejected : ∀ {i : Inputs} {t : Timing},
  i.r.timing = some t → ¬TimingSpec t → ∀ (fs : Fields) (ts cs : Status), verify i ≠ Outcome.agree fs ts cs -/
#guard_msgs in #check @ReceiptModel.inconsistent_timing_rejected

/-- info: 'ReceiptModel.inconsistent_timing_rejected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.inconsistent_timing_rejected

/-- info: @inconsistent_correctness_rejected : ∀ {i : Inputs} {c : Correctness},
  i.r.correctness = some c → ¬CorrectnessSpec c → ∀ (fs : Fields) (ts cs : Status), verify i ≠ Outcome.agree fs ts cs -/
#guard_msgs in #check @ReceiptModel.inconsistent_correctness_rejected

/-- info: 'ReceiptModel.inconsistent_correctness_rejected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.inconsistent_correctness_rejected

/-- info: @reproduced_means_retimed : ∀ {i : Inputs} {fs : Fields} {cs : Status},
  verify i = Outcome.agree fs Status.reproduced cs →
    ∃ o t,
      i.timing = Run.obs o ∧
        i.r.timing = some t ∧
          listed i.r "paired-timing" = true ∧ (if t.threshold.le o.ci0 = true then pass else fail) = t.verdict -/
#guard_msgs in #check @ReceiptModel.reproduced_means_retimed

/-- info: 'ReceiptModel.reproduced_means_retimed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.reproduced_means_retimed

/-- info: @skip_never_reproduced : ∀ {i : Inputs},
  i.timing = Run.skip →
    ∀ (fs : Fields) (cs : Status),
      verify i ≠ Outcome.agree fs Status.reproduced cs ∧ verify i ≠ Outcome.disagree fs Status.reproduced cs -/
#guard_msgs in #check @ReceiptModel.skip_never_reproduced

/-- info: 'ReceiptModel.skip_never_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.skip_never_reproduced

/-- info: @speedup_note_needs_reproduced : ∀ {i : Inputs},
  (∃ m, note i.r (verify i) = Note.faster m) ∨ note i.r (verify i) = Note.endToEnd →
    ∃ fs cs, verify i = Outcome.agree fs Status.reproduced cs -/
#guard_msgs in #check @ReceiptModel.speedup_note_needs_reproduced

/-- info: 'ReceiptModel.speedup_note_needs_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.speedup_note_needs_reproduced

/-- info: @agree_flushed_evidence : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs →
    ∀ {t : Timing},
      i.r.timing = some t →
        l2Mode t.l2 = "flushed" → 0 < t.l2Bytes ∧ 2 * t.l2Bytes ≤ t.l2ScrubBytes ∧ t.persistenceReset = true -/
#guard_msgs in #check @ReceiptModel.agree_flushed_evidence

/-- info: 'ReceiptModel.agree_flushed_evidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_flushed_evidence

/-- info: @retimed_in_recorded_mode : ∀ {i : Inputs} {fs : Fields} {cs : Status},
  verify i = Outcome.agree fs Status.reproduced cs →
    ∃ o t,
      i.timing = Run.obs o ∧
        i.r.timing = some t ∧
          l2Mode o.l2 = l2Mode t.l2 ∧
            l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset = true ∧ o.persistenceReset = true -/
#guard_msgs in #check @ReceiptModel.retimed_in_recorded_mode

/-- info: 'ReceiptModel.retimed_in_recorded_mode' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_in_recorded_mode

/-- info: @faster_note_names_retimed_mode : ∀ {i : Inputs} {m : String},
  note i.r (verify i) = Note.faster m →
    ∃ o t, i.timing = Run.obs o ∧ i.r.timing = some t ∧ l2Mode t.l2 = m ∧ l2Mode o.l2 = m -/
#guard_msgs in #check @ReceiptModel.faster_note_names_retimed_mode

/-- info: 'ReceiptModel.faster_note_names_retimed_mode' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.faster_note_names_retimed_mode

/-- info: @static_blind_to_consistent_timing : ∀ {i : Inputs} {t t' : Timing},
  i.timing = Run.skip →
    i.r.timing = some t →
      t.ok = true →
        t'.ok = true →
          t.verdict = t'.verdict →
            t.n = t'.n →
              verify
                  {
                    r :=
                      have __src := i.r;
                      { format := __src.format, createdAt := __src.createdAt, verdict := __src.verdict,
                        scope := __src.scope, baseline := __src.baseline, candidate := __src.candidate,
                        checks := __src.checks, correctness := __src.correctness, timing := some t',
                        endToEnd := __src.endToEnd, nvidia := __src.nvidia },
                    baseDigest := i.baseDigest, candDigest := i.candDigest, createdAtOK := i.createdAtOK,
                    gate := i.gate, static := i.static, parity := i.parity, timing := i.timing } =
                verify i -/
#guard_msgs in #check @ReceiptModel.static_blind_to_consistent_timing

/-- info: 'ReceiptModel.static_blind_to_consistent_timing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.static_blind_to_consistent_timing

/-- info: @agree_post_parity : ∀ {i : Inputs} {fs : Fields} {ts cs : Status},
  verify i = Outcome.agree fs ts cs →
    ∀ {t : Timing},
      i.r.timing = some t →
        t.persistenceReset = true ∧
          ∃ q, t.postParity = some q ∧ 0 < q.checked ∧ q.checked ≤ t.rounds ∧ q.passed = q.checked -/
#guard_msgs in #check @ReceiptModel.agree_post_parity

/-- info: 'ReceiptModel.agree_post_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_post_parity

/-- info: @retimed_post_parity : ∀ {i : Inputs} {fs : Fields} {cs : Status},
  verify i = Outcome.agree fs Status.reproduced cs →
    ∃ o q, i.timing = Run.obs o ∧ o.postParity = some q ∧ 0 < q.checked ∧ q.passed = q.checked -/
#guard_msgs in #check @ReceiptModel.retimed_post_parity

/-- info: 'ReceiptModel.retimed_post_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_post_parity
