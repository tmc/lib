import ReceiptModel.Proofs

/-!
# Pins

Each theorem the trust statement cites is pinned twice: its statement
(`#check`) and its axioms (`#print axioms`). A changed hypothesis or a new
axiom dependency fails the build. Regenerate by copying the real output;
never type it by hand.
-/

open ReceiptModel

/-- info: @agree_binary_digests : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl → i.r.baseline.sha256 = i.baseDigest ∧ i.r.candidate.sha256 = i.candDigest -/
#guard_msgs in #check @ReceiptModel.agree_binary_digests

/-- info: 'ReceiptModel.agree_binary_digests' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_binary_digests

/-- info: @agree_gate_digests : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ (c : Check),
      c ∈ i.r.checks →
        (c.name = "static-contract" → c.definitionDigest = i.gate.static) ∧
          (c.name = "device-parity" → c.definitionDigest = i.gate.parity) ∧
            (c.name = "paired-timing" → c.definitionDigest = i.gate.timing) -/
#guard_msgs in #check @ReceiptModel.agree_gate_digests

/-- info: 'ReceiptModel.agree_gate_digests' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_gate_digests

/-- info: @agree_valid : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl → valid i.r i.createdAtOK = true -/
#guard_msgs in #check @ReceiptModel.agree_valid

/-- info: 'ReceiptModel.agree_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_valid

/-- info: @agree_timing_consistent : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl → ∀ {t : Timing}, i.r.timing = some t → TimingSpec t -/
#guard_msgs in #check @ReceiptModel.agree_timing_consistent

/-- info: 'ReceiptModel.agree_timing_consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_timing_consistent

/-- info: @agree_correctness_consistent : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl → ∀ {c : Correctness}, i.r.correctness = some c → CorrectnessSpec c -/
#guard_msgs in #check @ReceiptModel.agree_correctness_consistent

/-- info: 'ReceiptModel.agree_correctness_consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_correctness_consistent

/-- info: @agree_claims_have_checks : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    (i.r.timing.isSome = true → listed i.r "paired-timing" = true) ∧
      (i.r.correctness.isSome = true → listed i.r "device-parity" = true) -/
#guard_msgs in #check @ReceiptModel.agree_claims_have_checks

/-- info: 'ReceiptModel.agree_claims_have_checks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_claims_have_checks

/-- info: @agree_assumptions : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ (a : String × Int),
      a ∈ i.r.baseline.launch.assumes ++ i.r.candidate.launch.assumes →
        (∀ (t : Timing), i.r.timing = some t → t.n % a.snd = 0) ∧
          ∀ (c : Correctness), i.r.correctness = some c → c.n % a.snd = 0 -/
#guard_msgs in #check @ReceiptModel.agree_assumptions

/-- info: 'ReceiptModel.agree_assumptions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_assumptions

/-- info: @inconsistent_timing_rejected : ∀ {i : Inputs} {t : Timing},
  i.r.timing = some t → ¬TimingSpec t → ∀ (fs : Fields) (cl : Claims), verify i ≠ Outcome.agree fs cl -/
#guard_msgs in #check @ReceiptModel.inconsistent_timing_rejected

/-- info: 'ReceiptModel.inconsistent_timing_rejected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.inconsistent_timing_rejected

/-- info: @inconsistent_correctness_rejected : ∀ {i : Inputs} {c : Correctness},
  i.r.correctness = some c → ¬CorrectnessSpec c → ∀ (fs : Fields) (cl : Claims), verify i ≠ Outcome.agree fs cl -/
#guard_msgs in #check @ReceiptModel.inconsistent_correctness_rejected

/-- info: 'ReceiptModel.inconsistent_correctness_rejected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.inconsistent_correctness_rejected

/-- info: @reproduced_means_retimed : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.timing = Status.reproduced →
      ∃ o t,
        i.timing = Run.obs o ∧
          i.r.timing = some t ∧
            listed i.r "paired-timing" = true ∧ (if obsClears t.threshold o = true then pass else fail) = t.verdict -/
#guard_msgs in #check @ReceiptModel.reproduced_means_retimed

/-- info: 'ReceiptModel.reproduced_means_retimed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.reproduced_means_retimed

/-- info: @skip_never_reproduced : ∀ {i : Inputs},
  i.timing = Run.skip →
    ∀ (fs : Fields) (cl : Claims),
      verify i = Outcome.agree fs cl ∨ verify i = Outcome.disagree fs cl → cl.timing ≠ Status.reproduced -/
#guard_msgs in #check @ReceiptModel.skip_never_reproduced

/-- info: 'ReceiptModel.skip_never_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.skip_never_reproduced

/-- info: @speedup_note_needs_reproduced : ∀ {i : Inputs},
  (∃ m k, note i.r (verify i) = Note.faster m k) ∨ note i.r (verify i) = Note.endToEnd →
    ∃ fs cl, verify i = Outcome.agree fs cl ∧ cl.timing = Status.reproduced -/
#guard_msgs in #check @ReceiptModel.speedup_note_needs_reproduced

/-- info: 'ReceiptModel.speedup_note_needs_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.speedup_note_needs_reproduced

/-- info: @agree_flushed_evidence : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ {t : Timing},
      i.r.timing = some t →
        l2Mode t.l2 = "flushed" → 0 < t.l2Bytes ∧ 2 * t.l2Bytes ≤ t.l2ScrubBytes ∧ t.persistenceReset = true -/
#guard_msgs in #check @ReceiptModel.agree_flushed_evidence

/-- info: 'ReceiptModel.agree_flushed_evidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_flushed_evidence

/-- info: @retimed_in_recorded_mode : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.timing = Status.reproduced →
      ∃ o t,
        i.timing = Run.obs o ∧
          i.r.timing = some t ∧
            l2Mode o.l2 = l2Mode t.l2 ∧
              l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset = true ∧ o.persistenceReset = true -/
#guard_msgs in #check @ReceiptModel.retimed_in_recorded_mode

/-- info: 'ReceiptModel.retimed_in_recorded_mode' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_in_recorded_mode

/-- info: @faster_note_names_retimed_mode : ∀ {i : Inputs} {m : String} {k : Nat},
  note i.r (verify i) = Note.faster m k →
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
              t.runs.isEmpty = t'.runs.isEmpty →
                verify
                    {
                      r :=
                        have __src := i.r;
                        { format := __src.format, createdAt := __src.createdAt, verdict := __src.verdict,
                          scope := __src.scope, baseline := __src.baseline, candidate := __src.candidate,
                          checks := __src.checks, correctness := __src.correctness, timing := some t',
                          assumptionsCheck := __src.assumptionsCheck, endToEnd := __src.endToEnd,
                          nvidia := __src.nvidia },
                      baseDigest := i.baseDigest, candDigest := i.candDigest, createdAtOK := i.createdAtOK,
                      gate := i.gate, static := i.static, parity := i.parity, timing := i.timing,
                      assumptions := i.assumptions } =
                  verify i -/
#guard_msgs in #check @ReceiptModel.static_blind_to_consistent_timing

/-- info: 'ReceiptModel.static_blind_to_consistent_timing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.static_blind_to_consistent_timing

/-- info: @agree_post_parity : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ {t : Timing},
      i.r.timing = some t →
        t.persistenceReset = true ∧
          ∃ q, t.postParity = some q ∧ 0 < q.checked ∧ q.checked ≤ t.rounds ∧ q.passed = q.checked -/
#guard_msgs in #check @ReceiptModel.agree_post_parity

/-- info: 'ReceiptModel.agree_post_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_post_parity

/-- info: @retimed_post_parity : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.timing = Status.reproduced →
      ∃ o,
        i.timing = Run.obs o ∧
          (o.runs = [] → ∃ q, o.postParity = some q ∧ 0 < q.checked ∧ q.passed = q.checked) ∧
            ∀ (x : RunObs), x ∈ o.runs → ∃ q, x.postParity = some q ∧ 0 < q.checked ∧ q.passed = q.checked -/
#guard_msgs in #check @ReceiptModel.retimed_post_parity

/-- info: 'ReceiptModel.retimed_post_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_post_parity

/-- info: @agree_runs_consistent : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl → ∀ {t : Timing}, i.r.timing = some t → t.runs ≠ [] → RunsSpec t -/
#guard_msgs in #check @ReceiptModel.agree_runs_consistent

/-- info: 'ReceiptModel.agree_runs_consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_runs_consistent

/-- info: @pass_needs_all_runs : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    i.r.verdict = pass →
      ∀ {t : Timing},
        i.r.timing = some t → t.threshold.le t.ci0 = true ∧ ∀ (x : TimingRun), x ∈ t.runs → t.threshold.le x.ci0 = true -/
#guard_msgs in #check @ReceiptModel.pass_needs_all_runs

/-- info: 'ReceiptModel.pass_needs_all_runs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.pass_needs_all_runs

/-- info: @retimed_all_runs_clear : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.timing = Status.reproduced →
      ∀ {t : Timing},
        i.r.timing = some t →
          t.verdict = pass →
            ∃ o,
              i.timing = Run.obs o ∧
                (o.runs = [] → t.threshold.le o.ci0 = true) ∧ ∀ (x : RunObs), x ∈ o.runs → t.threshold.le x.ci0 = true -/
#guard_msgs in #check @ReceiptModel.retimed_all_runs_clear

/-- info: 'ReceiptModel.retimed_all_runs_clear' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_all_runs_clear

/-- info: @retimed_v3_runs : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.timing = Status.reproduced →
      ∀ {t : Timing}, i.r.timing = some t → t.runs ≠ [] → ∃ o, i.timing = Run.obs o ∧ 3 ≤ o.runs.length -/
#guard_msgs in #check @ReceiptModel.retimed_v3_runs

/-- info: 'ReceiptModel.retimed_v3_runs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.retimed_v3_runs

/-- info: @failing_probe_violates_stated : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ {a : AssumptionsCheck},
      i.r.assumptionsCheck = some a →
        a.verdict = pass →
          (∀ (n : Int), n ∈ a.baseFailing → violates i.r.baseline.launch.assumes n = true) ∧
            ∀ (n : Int), n ∈ a.candFailing → violates i.r.candidate.launch.assumes n = true -/
#guard_msgs in #check @ReceiptModel.failing_probe_violates_stated

/-- info: 'ReceiptModel.failing_probe_violates_stated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.failing_probe_violates_stated

/-- info: @pass_needs_assumptions_pass : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    i.r.verdict = pass → ∀ {a : AssumptionsCheck}, i.r.assumptionsCheck = some a → a.verdict = pass -/
#guard_msgs in #check @ReceiptModel.pass_needs_assumptions_pass

/-- info: 'ReceiptModel.pass_needs_assumptions_pass' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.pass_needs_assumptions_pass

/-- info: @agree_v3_has_assumptions : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ {t : Timing}, i.r.timing = some t → t.runs ≠ [] → i.r.assumptionsCheck.isSome = true -/
#guard_msgs in #check @ReceiptModel.agree_v3_has_assumptions

/-- info: 'ReceiptModel.agree_v3_has_assumptions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_v3_has_assumptions

/-- info: @agree_probes_reproduced : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    ∀ {o : AsmObs},
      i.assumptions = Run.obs o →
        ∀ {a : AssumptionsCheck},
          i.r.assumptionsCheck = some a → o.baseFailing = a.baseFailing ∧ o.candFailing = a.candFailing -/
#guard_msgs in #check @ReceiptModel.agree_probes_reproduced

/-- info: 'ReceiptModel.agree_probes_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.agree_probes_reproduced

/-- info: @asm_reproduced_means_probed : ∀ {i : Inputs} {fs : Fields} {cl : Claims},
  verify i = Outcome.agree fs cl →
    cl.asm = Status.reproduced →
      ∃ o a,
        i.assumptions = Run.obs o ∧
          i.r.assumptionsCheck = some a ∧ o.baseFailing = a.baseFailing ∧ o.candFailing = a.candFailing -/
#guard_msgs in #check @ReceiptModel.asm_reproduced_means_probed

/-- info: 'ReceiptModel.asm_reproduced_means_probed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.asm_reproduced_means_probed

/-- info: @asm_skip_never_reproduced : ∀ {i : Inputs},
  i.assumptions = Run.skip →
    ∀ (fs : Fields) (cl : Claims),
      verify i = Outcome.agree fs cl ∨ verify i = Outcome.disagree fs cl → cl.asm ≠ Status.reproduced -/
#guard_msgs in #check @ReceiptModel.asm_skip_never_reproduced

/-- info: 'ReceiptModel.asm_skip_never_reproduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.asm_skip_never_reproduced

/-- info: @asm_static_line_means_skipped : ∀ {i : Inputs},
  asmLine i.r (verify i) = "assumptions unverified (static)" →
    ∃ fs cl, verify i = Outcome.agree fs cl ∧ cl.asm = Status.skipped -/
#guard_msgs in #check @ReceiptModel.asm_static_line_means_skipped

/-- info: 'ReceiptModel.asm_static_line_means_skipped' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.asm_static_line_means_skipped

/-- info: @asm_stated_line_means_unchecked : ∀ {i : Inputs},
  asmLine i.r (verify i) = "assumptions stated, not checked" →
    i.r.assumptionsCheck = none ∧ i.r.baseline.launch.assumes ++ i.r.candidate.launch.assumes ≠ [] -/
#guard_msgs in #check @ReceiptModel.asm_stated_line_means_unchecked

/-- info: 'ReceiptModel.asm_stated_line_means_unchecked' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ReceiptModel.asm_stated_line_means_unchecked
