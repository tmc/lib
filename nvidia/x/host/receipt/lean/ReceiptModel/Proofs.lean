import ReceiptModel.Verify
import ReceiptModel.F64Order

/-!
# What an AGREE asserts

Theorems about `verify` (the model of `receipt.Verify`). They are about the
model; the tie to the Go code is the differential test in
`../lean_tie_test.go`.
-/

namespace ReceiptModel
open Str

/-! ## Lemmas and statements -/

theorem allAgree_append (a b : Fields) : allAgree (a ++ b) = (allAgree a && allAgree b) := by
  simp [allAgree, List.all_append]

theorem allAgree_mem {fs : Fields} (h : allAgree fs = true) {f : String × Bool} (hf : f ∈ fs) : f.2 = true := by
  rw [allAgree, List.all_eq_true] at h
  exact h f hf

theorem verify_agree_pre {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    allAgree (preFields i) = true ∧ ∃ s, runChecks i i.r.checks ⟨preFields i, false, false, false⟩ = some s ∧
      allAgree s.fs = true ∧ fs = s.fs ∧ cl = claims i.r s := by
  unfold verify at h
  by_cases hp : allAgree (preFields i) = true
  · simp only [hp, Bool.not_true] at h
    refine ⟨hp, ?_⟩
    simp only [Bool.false_eq_true, ite_false] at h
    cases hs : runChecks i i.r.checks { fs := preFields i, corrRan := false, timRan := false, asmRan := false } with
    | none => simp [hs] at h
    | some s =>
      rw [hs] at h
      by_cases ha : allAgree s.fs = true
      · simp only [ha, ite_true, Outcome.agree.injEq] at h
        exact ⟨s, rfl, ha, h.1.symm, h.2.symm⟩
      · simp [ha] at h
  · simp [hp] at h

theorem F64.le_of_not_lt {x y : F64} (hx : x.finitePos = true) (hy : y.finitePos = true)
    (h : F64.lt x y = false) : F64.le y x = true := by
  cases x <;> cases y <;> simp_all [F64.finitePos, F64.isNaN, F64.isInf]
  rename_i m₁ e₁ m₂ e₂
  simp only [F64.le, F64.lt, F64.eq, F64.cmpFin] at *
  rw [Int.min_comm] at h
  generalize m₂ * 2 ^ (e₂ - min e₁ e₂).toNat = a at *
  generalize m₁ * 2 ^ (e₁ - min e₁ e₂).toNat = b at *
  by_cases h1 : a < b <;> by_cases h2 : b < a <;> by_cases h3 : a = b <;> simp_all <;> omega

theorem preFields_agree {i : Inputs} (hp : allAgree (preFields i) = true) :
    i.r.baseline.sha256 = i.baseDigest ∧ i.r.candidate.sha256 = i.candDigest ∧
    valid i.r i.createdAtOK = true ∧ allAgree (digestFields i) = true := by
  simp only [preFields, allAgree_append] at hp
  simp [allAgree] at hp
  refine ⟨hp.1.1, hp.1.2.1, hp.1.2.2, ?_⟩
  simpa [allAgree] using hp.2

theorem digestFieldsFrom_agree {i : Inputs} {k : Nat} {cs : List Check}
    (h : allAgree (digestFieldsFrom i k cs) = true) :
    ∀ c ∈ cs, ∀ d, expectedDigest i c.name = some d → c.definitionDigest = d := by
  induction cs generalizing k with
  | nil => simp
  | cons c cs ih =>
    simp only [digestFieldsFrom, allAgree_append, Bool.and_eq_true] at h
    intro c' hc' d hd
    cases hc' with
    | head => rw [hd] at h; simpa [allAgree] using h.1
    | tail _ hm => exact ih h.2 c' hm d hd

theorem checkVerdict_some {cs : List Check} {c : Check} (hc : c ∈ cs) :
    (checkVerdict cs c.name).isSome = true := by
  simp only [checkVerdict, Option.isSome_map]
  rw [List.find?_isSome]
  exact ⟨c, hc, by simp⟩

theorem valid_timing {r : Receipt} {b : Bool} (h : valid r b = true) {t : Timing}
    (ht : r.timing = some t) : t.ok = true := by
  simp only [valid, ht, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.1.1.2

theorem valid_assumptions {r : Receipt} {b : Bool} (h : valid r b = true) {a : AssumptionsCheck}
    (ha : r.assumptionsCheck = some a) : a.ok r = true := by
  simp only [valid, ha, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.1.2

theorem valid_correctness {r : Receipt} {b : Bool} (h : valid r b = true) {c : Correctness}
    (hc : r.correctness = some c) : c.ok = true := by
  simp only [valid, hc, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.1.1.1.2

theorem valid_sections {r : Receipt} {b : Bool} (h : valid r b = true) : sectionsAgree r = true := by
  simp only [valid, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.2

theorem sections_parity {r : Receipt} (h : sectionsAgree r = true) {c : Check} (hc : c ∈ r.checks)
    (hn : c.name = "device-parity") : r.correctness.isSome = true := by
  have := checkVerdict_some hc
  rw [hn] at this
  unfold sectionsAgree at h
  revert h this
  cases r.correctness <;> cases checkVerdict r.checks "device-parity" <;> simp

theorem sections_timing {r : Receipt} (h : sectionsAgree r = true) {c : Check} (hc : c ∈ r.checks)
    (hn : c.name = "paired-timing") : r.timing.isSome = true := by
  have := checkVerdict_some hc
  rw [hn] at this
  unfold sectionsAgree at h
  revert h this
  cases r.timing <;> cases checkVerdict r.checks "paired-timing" <;> simp

/-- The timing statistic-consistency predicate, stated as the rules in
VERIFY.md. -/
structure TimingSpec (t : Timing) : Prop where
  n_pos : 0 < t.n
  warmup_nonneg : 0 ≤ t.warmup
  rounds_ge : 10 ≤ t.rounds
  order_set : blank t.orderRandomization = false
  resamples_ge : 100 ≤ t.bootstrapResamples
  base_pos : t.baselineMedianUs.finitePos = true
  cand_pos : t.candidateMedianUs.finitePos = true
  median_pos : t.medianSpeedup.finitePos = true
  ci0_pos : t.ci0.finitePos = true
  ci1_pos : t.ci1.finitePos = true
  ci0_le_median : F64.le t.ci0 t.medianSpeedup = true
  median_le_ci1 : F64.le t.medianSpeedup t.ci1 = true
  threshold_pos : t.threshold.finitePos = true
  device_set : blank t.deviceName = false
  driver_set : blank t.driverVersion = false
  no_host_paths : hasHostPath t.deviceName = false ∧ hasHostPath t.driverVersion = false ∧
    hasHostPath t.detail = false
  verdict_rule : t.verdict = (if F64.le t.threshold t.ci0 then pass else fail)
  l2_rule : l2Ok (l2Mode t.l2) t.l2Bytes t.l2ScrubBytes t.persistenceReset = true
  reset_rule : t.persistenceReset = true
  post_rule : postOk t.postParity t.rounds = true
  runs_rule : runsOk t = true

/-- The correctness consistency predicate: field rules, and the verdict is
the one the metrics imply. -/
structure CorrectnessSpec (c : Correctness) : Prop where
  fields : c.ok = true
  n_pos : 0 < c.n
  mismatches_range : 0 ≤ c.mismatches ∧ c.mismatches ≤ c.n
  verdict_rule : c.verdict = (if c.wantPass then pass else fail)

theorem timing_ok_spec {t : Timing} (h : t.ok = true) : TimingSpec t := by
  simp only [Timing.ok, Bool.and_eq_true, Bool.not_eq_true', Bool.or_eq_false_iff,
    decide_eq_true_eq, and_assoc] at h
  obtain ⟨hn, hw, hr, ho, hb, hbase, hcand, hmed, hc0, hc1, hlt0, hlt1, hthr,
    hdev, hdrv, hp1, hp2, hp3, _, hv, hl, hrs, hpp, hruns⟩ := h
  exact {
    n_pos := hn, warmup_nonneg := hw, rounds_ge := hr, order_set := ho, resamples_ge := hb,
    base_pos := hbase, cand_pos := hcand, median_pos := hmed, ci0_pos := hc0, ci1_pos := hc1,
    ci0_le_median := F64.le_of_not_lt hmed hc0 hlt0,
    median_le_ci1 := F64.le_of_not_lt hc1 hmed hlt1,
    threshold_pos := hthr, device_set := hdev, driver_set := hdrv,
    no_host_paths := ⟨hp1, hp2, hp3⟩,
    verdict_rule := by simpa using hv, l2_rule := hl, reset_rule := hrs, post_rule := hpp,
    runs_rule := hruns }

theorem correctness_ok_spec {c : Correctness} (h : c.ok = true) : CorrectnessSpec c := by
  have h' := h
  simp only [Correctness.ok, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, and_assoc] at h'
  obtain ⟨_, _, _, hn, _, _, _, _, hm0, hmn, _, _, _, hv⟩ := h'
  exact { fields := h, n_pos := hn, mismatches_range := ⟨hm0, hmn⟩, verdict_rule := by simpa using hv }

theorem step_inv {i : Inputs} {s s₁ : St} {c : Check} (h : step i s c = some s₁) :
    (∀ f ∈ s.fs, f ∈ s₁.fs) ∧
    (s₁.timRan = true → s.timRan = true ∨
      (c.name = "paired-timing" ∧ ∃ o, i.timing = .obs o ∧ ∀ f ∈ timFields i c o, f ∈ s₁.fs)) ∧
    (i.timing = .skip → s₁.timRan = s.timRan) := by
  unfold step at h
  by_cases h1 : c.name = "static-contract"
  · simp only [h1] at h
    cases hst : i.static <;> simp [hst] at h <;> subst h <;> simp_all
  · by_cases h2 : c.name = "device-parity"
    · simp only [h2, ite_true, beq_iff_eq] at h
      cases hp : i.parity <;> simp [hp] at h <;> subst h <;> simp_all
    · by_cases h3a : c.name = "shape-assumptions"
      · simp only [h3a, ite_true, beq_iff_eq] at h
        cases ha : i.assumptions <;> simp [ha] at h <;> subst h <;> simp_all
      · by_cases h3 : c.name = "paired-timing"
        · simp only [h3, ite_true, beq_iff_eq] at h
          cases ht : i.timing <;> simp [ht] at h <;> subst h <;> simp_all
        · simp [h1, h2, h3a, h3] at h

theorem run_inv {i : Inputs} : ∀ {cs : List Check} {s s' : St}, runChecks i cs s = some s' →
    (∀ f ∈ s.fs, f ∈ s'.fs) ∧
    (s'.timRan = true → s.timRan = true ∨
      ∃ c ∈ cs, c.name = "paired-timing" ∧ ∃ o, i.timing = .obs o ∧ ∀ f ∈ timFields i c o, f ∈ s'.fs) ∧
    (i.timing = .skip → s'.timRan = s.timRan)
  | [], s, s', h => by simp [runChecks] at h; subst h; simp
  | c :: cs, s, s', h => by
    simp only [runChecks, Option.bind_eq_some_iff] at h
    obtain ⟨s₁, h1, h2⟩ := h
    obtain ⟨m1, t1, k1⟩ := step_inv h1
    obtain ⟨m2, t2, k2⟩ := run_inv h2
    refine ⟨fun f hf => m2 f (m1 f hf), ?_, ?_⟩
    · intro hr
      rcases t2 hr with h | ⟨c', hc', rest⟩
      · rcases t1 h with h' | ⟨hn, o, ho, hf⟩
        · exact Or.inl h'
        · exact Or.inr ⟨c, List.mem_cons_self, hn, o, ho, fun f hff => m2 f (hf f hff)⟩
      · exact Or.inr ⟨c', List.mem_cons_of_mem _ hc', rest⟩
    · intro hs; rw [k2 hs, k1 hs]

/-- AGREE ⇒ both recorded binary digests equal the digests of the supplied
bytes. -/
theorem agree_binary_digests {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    i.r.baseline.sha256 = i.baseDigest ∧ i.r.candidate.sha256 = i.candDigest := by
  have := preFields_agree (verify_agree_pre h).1
  exact ⟨this.1, this.2.1⟩

/-- AGREE ⇒ every `Validate` rule holds. -/
theorem agree_valid {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    valid i.r i.createdAtOK = true :=
  (preFields_agree (verify_agree_pre h).1).2.2.1

/-- AGREE ⇒ every check with a standard name carries the canonical
definition digest. -/
theorem agree_gate_digests {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    ∀ c ∈ i.r.checks,
      (c.name = "static-contract" → c.definitionDigest = i.gate.static) ∧
      (c.name = "device-parity" → c.definitionDigest = i.gate.parity) ∧
      (c.name = "paired-timing" → c.definitionDigest = i.gate.timing) := by
  have hd := digestFieldsFrom_agree (preFields_agree (verify_agree_pre h).1).2.2.2
  have hs := valid_sections (agree_valid h)
  intro c hc
  refine ⟨fun hn => hd c hc _ ?_, fun hn => hd c hc _ ?_, fun hn => hd c hc _ ?_⟩
  · simp [expectedDigest, hn]
  · simp [expectedDigest, hn, sections_parity hs hc hn]
  · simp [expectedDigest, hn, sections_timing hs hc hn]

/-- AGREE ⇒ the timing section, if any, is statistically consistent. -/
theorem agree_timing_consistent {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {t : Timing} (ht : i.r.timing = some t) : TimingSpec t :=
  timing_ok_spec (valid_timing (agree_valid h) ht)

/-- AGREE ⇒ the correctness section, if any, is consistent. -/
theorem agree_correctness_consistent {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {c : Correctness} (hc : i.r.correctness = some c) : CorrectnessSpec c :=
  correctness_ok_spec (valid_correctness (agree_valid h) hc)

theorem listed_of_checkVerdict {r : Receipt} {name : String}
    (h : (checkVerdict r.checks name).isSome = true) : listed r name = true := by
  simp only [checkVerdict, Option.isSome_map] at h
  rw [List.find?_isSome] at h
  obtain ⟨c, hc, hn⟩ := h
  simp only [listed, List.any_eq_true]
  exact ⟨c, hc, hn⟩

/-- AGREE ⇒ every claim is backed by its listed check: a timing section by
`paired-timing`, a correctness section by `device-parity`. (v0 lacked this
rule, so a re-timing verify could agree without re-timing.) -/
theorem agree_claims_have_checks {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    (i.r.timing.isSome = true → listed i.r "paired-timing" = true) ∧
    (i.r.correctness.isSome = true → listed i.r "device-parity" = true) := by
  have hs := valid_sections (agree_valid h)
  unfold sectionsAgree at hs
  constructor
  · intro ht
    apply listed_of_checkVerdict
    revert hs ht
    cases i.r.correctness <;> cases checkVerdict i.r.checks "device-parity" <;>
      cases i.r.timing <;> cases checkVerdict i.r.checks "paired-timing" <;> simp
  · intro hc
    apply listed_of_checkVerdict
    revert hs hc
    cases i.r.correctness <;> cases checkVerdict i.r.checks "device-parity" <;>
      cases i.r.timing <;> cases checkVerdict i.r.checks "paired-timing" <;> simp

/-- AGREE ⇒ every tested `n` satisfies every shape assumption either
contract states. -/
theorem agree_assumptions {i : Inputs} {fs cl} (h : verify i = .agree fs cl) :
    ∀ a ∈ i.r.baseline.launch.assumes ++ i.r.candidate.launch.assumes,
      (∀ t, i.r.timing = some t → t.n % a.2 = 0) ∧
      (∀ c, i.r.correctness = some c → c.n % a.2 = 0) := by
  have hv := agree_valid h
  have ha : assumptionsHold i.r = true := by
    simp only [valid, Bool.and_eq_true] at hv
    exact hv.1.1.1.2
  intro a ha'
  simp only [assumptionsHold, List.all_eq_true] at ha
  have := ha a ha'
  constructor
  · intro t ht
    simp [ht] at this
    exact this t.n (Or.inr rfl)
  · intro c hc
    simp [hc] at this
    exact this.1

theorem inconsistent_timing_rejected {i : Inputs} {t : Timing}
    (ht : i.r.timing = some t) (hbad : ¬ TimingSpec t) :
    ∀ fs cl, verify i ≠ .agree fs cl :=
  fun _ _ h => hbad (agree_timing_consistent h ht)

theorem inconsistent_correctness_rejected {i : Inputs} {c : Correctness}
    (hc : i.r.correctness = some c) (hbad : ¬ CorrectnessSpec c) :
    ∀ fs cl, verify i ≠ .agree fs cl :=
  fun _ _ h => hbad (agree_correctness_consistent h hc)

theorem status_reproduced {p l r : Bool} (h : status p l r = .reproduced) : p = true ∧ r = true := by
  unfold status at h
  cases p <;> cases r <;> cases l <;> simp_all

/-- A reproduced timing status means the runner returned a timing
observation in this verify, the receipt lists `paired-timing`, and the
CI lower bound of every observed run clears the recorded threshold exactly
when the recorded verdict is PASS. -/
theorem reproduced_means_retimed {i : Inputs} {fs cl} (h : verify i = .agree fs cl) (hrep : cl.timing = .reproduced) :
    ∃ o t, i.timing = .obs o ∧ i.r.timing = some t ∧ listed i.r "paired-timing" = true ∧
      (if obsClears t.threshold o then pass else fail) = t.verdict := by
  obtain ⟨_, s, hs, ha, -, hcl⟩ := verify_agree_pre h
  obtain ⟨hp, hr⟩ := status_reproduced (hcl ▸ hrep)
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨-, htr, -⟩ := run_inv hs
  rcases htr hr with h0 | ⟨c, hc, hn, o, ho, hf⟩
  · simp at h0
  · refine ⟨o, t, ho, ht, ?_, ?_⟩
    · simp only [listed, List.any_eq_true, beq_iff_eq]; exact ⟨c, hc, hn⟩
    · have := allAgree_mem ha (hf ("timing.verdict", obsTimingVerdict i o == t.verdict)
        (by simp [timFields, ht]))
      simp [obsTimingVerdict, ht] at this
      exact this

/-- A reproduced timing status on a PASS timing section means every run of
this verify's re-timing (or its single run) cleared the threshold; a run
whose CI bound is NaN clears nothing. -/
theorem retimed_all_runs_clear {i : Inputs} {fs cl} (h : verify i = .agree fs cl) (hrep : cl.timing = .reproduced)
    {t : Timing} (ht : i.r.timing = some t) (hp : t.verdict = pass) :
    ∃ o, i.timing = .obs o ∧ (o.runs = [] → F64.le t.threshold o.ci0 = true) ∧
      ∀ x ∈ o.runs, F64.le t.threshold x.ci0 = true := by
  obtain ⟨o, t', ho, ht', -, hv⟩ := reproduced_means_retimed h hrep
  rw [ht] at ht'
  cases ht'
  rw [hp] at hv
  have hc : obsClears t.threshold o = true := by
    cases hcl : obsClears t.threshold o
    · simp [hcl, pass, fail] at hv
    · rfl
  refine ⟨o, ho, fun he => ?_, fun x hx => ?_⟩
  · simpa [obsClears, he] using hc
  · have hne : o.runs.isEmpty = false := by cases hr : o.runs <;> simp_all
    simp only [obsClears, hne, Bool.false_eq_true, ite_false, List.all_eq_true] at hc
    exact hc x hx

theorem status_not_ran {p l : Bool} : status p l false ≠ .reproduced := by
  unfold status; cases p <;> cases l <;> simp

/-- A runner that skips `paired-timing` (static mode) never yields a
reproduced timing status, whatever the outcome. -/
theorem skip_never_reproduced {i : Inputs} (hs : i.timing = .skip) :
    ∀ fs cl, (verify i = .agree fs cl ∨ verify i = .disagree fs cl) → cl.timing ≠ .reproduced := by
  intro fs cl h
  unfold verify at h
  by_cases hp : allAgree (preFields i) = true
  · simp only [hp, Bool.not_true, Bool.false_eq_true, ite_false] at h
    cases hr : runChecks i i.r.checks ⟨preFields i, false, false, false⟩ with
    | none => rw [hr] at h; simp at h
    | some s =>
      have hk : s.timRan = false := (run_inv hr).2.2 hs
      rw [hr] at h
      have hcl : cl = claims i.r s := by
        simp only at h
        split at h <;> rcases h with h | h <;> simp at h <;> exact h.2.symm
      subst hcl
      simp only [claims, hk]
      exact status_not_ran
  · simp only [hp, Bool.not_false, ite_true] at h
    rcases h with h | h <;> simp at h
    rw [← h.2]
    exact status_not_ran

/-- The only outcomes whose note is a speedup statement are AGREE with a
reproduced timing status. -/
theorem speedup_note_needs_reproduced {i : Inputs}
    (h : (∃ m k, note i.r (verify i) = .faster m k) ∨ note i.r (verify i) = .endToEnd) :
    ∃ fs cl, verify i = .agree fs cl ∧ cl.timing = .reproduced := by
  generalize verify i = o at *
  cases o with
  | agree fs cl =>
    refine ⟨fs, cl, rfl, ?_⟩
    cases ht : cl.timing <;> simp [note, ht] at h <;> (try split at h) <;> simp_all
  | _ => simp [note] at h

theorem l2Ok_flushed {b s : Int} {r : Bool} (h : l2Ok "flushed" b s r = true) :
    0 < b ∧ 2 * b ≤ s ∧ r = true := by
  simp only [l2Ok] at h
  simp at h
  obtain ⟨_, ⟨h1, h2⟩, h3⟩ := h
  exact ⟨h1, h2, h3⟩

/-- AGREE ⇒ a timing section that claims flushed L2 records the device's
L2 size, a scrub of at least twice that size, and the persistence reset. -/
theorem agree_flushed_evidence {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {t : Timing} (ht : i.r.timing = some t) (hm : l2Mode t.l2 = "flushed") :
    0 < t.l2Bytes ∧ 2 * t.l2Bytes ≤ t.l2ScrubBytes ∧ t.persistenceReset = true := by
  have := (agree_timing_consistent h ht).l2_rule
  rw [hm] at this
  exact l2Ok_flushed this

/-- A reproduced timing status means the re-timing ran in the recorded L2
mode, with the evidence that mode requires, and reset L2 persistence. -/
theorem retimed_in_recorded_mode {i : Inputs} {fs cl} (h : verify i = .agree fs cl) (hrep : cl.timing = .reproduced) :
    ∃ o t, i.timing = .obs o ∧ i.r.timing = some t ∧ l2Mode o.l2 = l2Mode t.l2 ∧
      l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset = true ∧
      o.persistenceReset = true := by
  obtain ⟨_, s, hs, ha, -, hcl⟩ := verify_agree_pre h
  obtain ⟨hp, hr⟩ := status_reproduced (hcl ▸ hrep)
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨-, htr, -⟩ := run_inv hs
  rcases htr hr with h0 | ⟨c, -, -, o, ho, hf⟩
  · simp at h0
  · have hl := allAgree_mem ha (hf ("timing.l2", l2Mode o.l2 == l2Mode t.l2 &&
        l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset) (by simp [timFields, ht]))
    have hr' := allAgree_mem ha (hf ("timing.persistence_reset", o.persistenceReset)
      (by simp [timFields, ht]))
    simp only [Bool.and_eq_true, beq_iff_eq] at hl
    exact ⟨o, t, ho, ht, hl.1, hl.2, hr'⟩

theorem postOk_spec {p : Option PostParity} {rounds : Int} (h : postOk p rounds = true) :
    ∃ q, p = some q ∧ 0 < q.checked ∧ q.checked ≤ rounds ∧ q.passed = q.checked := by
  cases p with
  | none => simp [postOk] at h
  | some q =>
    simp only [postOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
    exact ⟨q, rfl, h.1.1, h.1.2, h.2⟩

/-- AGREE ⇒ the timing section, if any, records that between 1 and `rounds`
timed candidate launches were parity-checked after timing began, that all
of them passed, and that L2 persistence was reset. -/
theorem agree_post_parity {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {t : Timing} (ht : i.r.timing = some t) :
    t.persistenceReset = true ∧
      ∃ q, t.postParity = some q ∧ 0 < q.checked ∧ q.checked ≤ t.rounds ∧ q.passed = q.checked :=
  have hs := agree_timing_consistent h ht
  ⟨hs.reset_rule, postOk_spec hs.post_rule⟩

theorem postObsOk1_spec {p : Option PostParity} (h : postObsOk1 p = true) :
    ∃ q, p = some q ∧ 0 < q.checked ∧ q.passed = q.checked := by
  cases p with
  | none => simp [postObsOk1] at h
  | some q =>
    simp only [postObsOk1, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
    exact ⟨q, rfl, h.1, h.2⟩

/-- A reproduced timing status means every run of this verify's re-timing
(or its single run) parity-checked at least one timed candidate launch, and
every checked launch passed. -/
theorem retimed_post_parity {i : Inputs} {fs cl} (h : verify i = .agree fs cl) (hrep : cl.timing = .reproduced) :
    ∃ o, i.timing = .obs o ∧
      (o.runs = [] → ∃ q, o.postParity = some q ∧ 0 < q.checked ∧ q.passed = q.checked) ∧
      (∀ x ∈ o.runs, ∃ q, x.postParity = some q ∧ 0 < q.checked ∧ q.passed = q.checked) := by
  obtain ⟨_, s, hs, ha, -, hcl⟩ := verify_agree_pre h
  obtain ⟨hp, hr⟩ := status_reproduced (hcl ▸ hrep)
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨-, htr, -⟩ := run_inv hs
  rcases htr hr with h0 | ⟨c, -, -, o, ho, hf⟩
  · simp at h0
  · have hq := allAgree_mem ha (hf ("timing.post_parity", postObsOk o)
      (by simp [timFields, ht]))
    refine ⟨o, ho, fun he => ?_, fun x hx => ?_⟩
    · simp only [postObsOk, he, List.isEmpty_nil, ite_true] at hq
      exact postObsOk1_spec hq
    · have hne : o.runs.isEmpty = false := by cases hr : o.runs <;> simp_all
      simp only [postObsOk, hne, Bool.false_eq_true, ite_false, List.all_eq_true] at hq
      exact postObsOk1_spec (hq x hx)

/-- A speedup note names the L2 mode the timing was re-run in: "faster in
isolation (flushed L2)" only if this verify re-timed with a flushed L2. -/
theorem faster_note_names_retimed_mode {i : Inputs} {m : String} {k : Nat}
    (h : note i.r (verify i) = .faster m k) :
    ∃ o t, i.timing = .obs o ∧ i.r.timing = some t ∧ l2Mode t.l2 = m ∧ l2Mode o.l2 = m := by
  obtain ⟨fs, cl, hv, hrep⟩ := speedup_note_needs_reproduced (Or.inl ⟨m, k, h⟩)
  obtain ⟨o, t, ho, ht, hm, -, -⟩ := retimed_in_recorded_mode hv hrep
  rw [hv] at h
  simp only [note, hrep] at h
  split at h
  · simp at h
  · split at h
    · simp only [Note.faster.injEq, timingMode, ht] at h
      exact ⟨o, t, ho, ht, h.1, hm.trans h.1⟩
    · simp at h

theorem timing_pass_iff {t : Timing} (h : t.ok = true) :
    (t.verdict == pass && F64.le t.threshold t.ci0) = (t.verdict == pass) := by
  have hv := (timing_ok_spec h).verdict_rule
  cases hl : F64.le t.threshold t.ci0 <;> simp [hl] at hv <;> simp [hv, pass, fail]

theorem valid_timing_swap {r : Receipt} {b : Bool} {t t' : Timing} (ht : r.timing = some t)
    (hok : t.ok = true) (hok' : t'.ok = true) (hv : t.verdict = t'.verdict) (hn : t.n = t'.n)
    (hr : t.runs.isEmpty = t'.runs.isEmpty) :
    valid { r with timing := some t' } b = valid r b := by
  have h1 := timing_pass_iff hok
  have h2 := timing_pass_iff hok'
  simp only [valid, sectionsAgree, completePass, scopeAgrees, assumptionsHold, ht, hok, hok',
    Option.any_some, hr]
  rw [h1, h2, hv]
  have hasm : ∀ a : AssumptionsCheck, a.ok { r with timing := some t' } = a.ok r := fun _ => rfl
  simp only [hasm]
  cases checkVerdict r.checks "paired-timing" <;> simp [hv, hn]

theorem step_timing_swap {i : Inputs} {t' : Timing} (hs : i.timing = .skip) (s : St) (c : Check) :
    step { i with r := { i.r with timing := some t' } } s c = step i s c := by
  unfold step
  simp only [hs]
  rfl

theorem run_timing_swap {i : Inputs} {t' : Timing} (hs : i.timing = .skip) :
    ∀ (cs : List Check) (s : St),
      runChecks { i with r := { i.r with timing := some t' } } cs s = runChecks i cs s
  | [], _ => rfl
  | c :: cs, s => by
    simp only [runChecks, step_timing_swap hs s c]
    congr 1
    funext s₁
    exact run_timing_swap hs cs s₁

theorem digest_timing_swap {i : Inputs} {t t' : Timing} (ht : i.r.timing = some t) :
    ∀ k cs, digestFieldsFrom { i with r := { i.r with timing := some t' } } k cs =
      digestFieldsFrom i k cs
  | _, [] => rfl
  | k, c :: cs => by
    simp only [digestFieldsFrom, digest_timing_swap ht (k + 1) cs]
    simp [expectedDigest, ht]

/-- Static mode cannot see consistent timing forgery: replacing the timing
section by any other consistent one with the same verdict and the same `n`
and the same gate version (all covered by the `paired-timing` gate digest,
an input here) leaves the outcome unchanged. -/
theorem static_blind_to_consistent_timing {i : Inputs} {t t' : Timing}
    (hs : i.timing = .skip) (ht : i.r.timing = some t)
    (hok : t.ok = true) (hok' : t'.ok = true) (hv : t.verdict = t'.verdict)
    (hn : t.n = t'.n) (hr : t.runs.isEmpty = t'.runs.isEmpty) :
    verify { i with r := { i.r with timing := some t' } } = verify i := by
  have hpre : preFields { i with r := { i.r with timing := some t' } } = preFields i := by
    simp only [preFields, digestFields]
    rw [valid_timing_swap ht hok hok' hv hn hr, digest_timing_swap ht]
  unfold verify
  rw [hpre]
  simp only [run_timing_swap hs, ht, Option.isSome_some, claims, listed]

/-! ## Gate version 3: independent runs -/

theorem F64.lt_irrefl (x : F64) : F64.lt x x = false := by
  cases x <;> simp [F64.lt, F64.cmpFin]

/-- The fold `worstRun` runs keeps a member of the list that no run is
strictly below. -/
theorem worst_fold (xs : List TimingRun) : ∀ (w : TimingRun) (seen : List TimingRun),
    (∀ z ∈ seen, F64.lt z.ci0 w.ci0 = false) → w ∈ seen →
    let w' := xs.foldl (fun w y => if F64.lt y.ci0 w.ci0 then y else w) w
    w' ∈ seen ++ xs ∧ ∀ z ∈ seen ++ xs, F64.lt z.ci0 w'.ci0 = false := by
  induction xs with
  | nil => intro w seen hmin hw; simpa using ⟨hw, hmin⟩
  | cons y ys ih =>
    intro w seen hmin hw
    simp only [List.foldl_cons]
    by_cases hy : F64.lt y.ci0 w.ci0 = true
    · simp only [hy, ite_true]
      have h := ih y (seen ++ [y]) (by
        intro z hz
        simp only [List.mem_append, List.mem_singleton] at hz
        rcases hz with hz | rfl
        · cases hzy : F64.lt z.ci0 y.ci0
          · rfl
          · have := F64.lt_trans hzy hy; rw [hmin z hz] at this; simp at this
        · exact F64.lt_irrefl _) (by simp)
      simpa using h
    · simp only [hy, Bool.false_eq_true, ite_false]
      have h := ih w (seen ++ [y]) (by
        intro z hz
        simp only [List.mem_append, List.mem_singleton] at hz
        rcases hz with hz | rfl
        · exact hmin z hz
        · simpa using hy) (by simp [hw])
      simpa using h

/-- `worstRun` returns a run no run is strictly below. -/
theorem worstRun_min {runs : List TimingRun} {w : TimingRun} (h : worstRun runs = some w) :
    w ∈ runs ∧ ∀ x ∈ runs, F64.lt x.ci0 w.ci0 = false := by
  cases runs with
  | nil => simp [worstRun] at h
  | cons x xs =>
    simp only [worstRun, Option.some.injEq] at h
    have := worst_fold xs x [x] (by simp [F64.lt_irrefl]) (by simp)
    rw [h] at this
    simpa using this

/-- The gate-version-3 rules for the runs of a timing section. -/
structure RunsSpec (t : Timing) : Prop where
  at_least_three : 3 ≤ t.runs.length
  seeds_distinct : seedsDistinct t.runs = true
  seeds_derived : t.seedsDerived = true
  runs_consistent : ∀ x ∈ t.runs, x.ok t.rounds = true
  /-- The top-level numbers are those of a run no run is below. -/
  top_is_worst : ∃ w ∈ t.runs, (∀ x ∈ t.runs, F64.lt x.ci0 w.ci0 = false) ∧
    F64.eq t.ci0 w.ci0 = true ∧ F64.eq t.medianSpeedup w.medianSpeedup = true ∧
    t.postParity = w.postParity

theorem runs_spec {t : Timing} (h : runsOk t = true) (hne : t.runs ≠ []) : RunsSpec t := by
  have he : t.runs.isEmpty = false := by cases hr : t.runs <;> simp_all
  simp only [runsOk, he, Bool.false_eq_true, ite_false, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨h3, hd⟩, hder⟩, hok⟩, htop⟩, -⟩ := h
  cases hw : worstRun t.runs with
  | none => simp [topIsWorst, hw] at htop
  | some w =>
    simp only [topIsWorst, hw, Bool.and_eq_true] at htop
    obtain ⟨hwm, hmin⟩ := worstRun_min hw
    exact ⟨h3, hd, hder, hok, w, hwm, hmin, htop.1.1.2, htop.1.1.1.2, by simpa [beq_iff_eq] using htop.2⟩

/-- AGREE ⇒ a gate-version-3 timing section has at least three runs with
distinct seeds, each consistent, and its top-level numbers are the worst
run's. -/
theorem agree_runs_consistent {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {t : Timing} (ht : i.r.timing = some t) (hne : t.runs ≠ []) : RunsSpec t :=
  runs_spec (agree_timing_consistent h ht).runs_rule hne

theorem valid_completePass {r : Receipt} {b : Bool} (h : valid r b = true) :
    (r.verdict == pass) = completePass r := by
  simp only [valid, Bool.and_eq_true] at h
  simpa using h.2

theorem completePass_timing {r : Receipt} (h : completePass r = true) {t : Timing}
    (ht : r.timing = some t) : t.verdict = pass ∧ F64.le t.threshold t.ci0 = true := by
  simp only [completePass, ht, Bool.and_eq_true, beq_iff_eq] at h
  exact h.1.1.2

/-- AGREE on a PASS receipt ⇒ every run's CI95 lower bound clears the
threshold, not only the run reported at top level. -/
theorem pass_needs_all_runs {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    (hp : i.r.verdict = pass) {t : Timing} (ht : i.r.timing = some t) :
    F64.le t.threshold t.ci0 = true ∧ ∀ x ∈ t.runs, F64.le t.threshold x.ci0 = true := by
  have hv := agree_valid h
  have hc : completePass i.r = true := by rw [← valid_completePass hv, hp]; rfl
  have hthr := (completePass_timing hc ht).2
  refine ⟨hthr, fun x hx => ?_⟩
  have hne : t.runs ≠ [] := List.ne_nil_of_mem hx
  obtain ⟨-, -, -, hok, w, hw, hmin, heq, -, -⟩ := agree_runs_consistent h ht hne
  have hxf := hok x hx
  have hwf := hok w hw
  simp only [TimingRun.ok, Bool.and_eq_true] at hxf hwf
  have hwx : F64.le w.ci0 x.ci0 = true := F64.le_of_not_lt hxf.1.1.1.2 hwf.1.1.1.2 (hmin x hx)
  have htw : F64.le t.ci0 w.ci0 = true := by simp [F64.le, heq]
  exact F64.le_trans hthr (F64.le_trans htw hwx)

/-! ## Shape assumptions -/

theorem assumptions_ok_spec {a : AssumptionsCheck} {r : Receipt} (h : a.ok r = true) :
    a.probes = probeSet a.n0 ∧ a.verdict = asmVerdict r a.baseFailing a.candFailing := by
  simp only [AssumptionsCheck.ok, Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1.2, h.2⟩

/-- AGREE on a receipt whose shape-assumptions check passed ⇒ every probe
size an artifact failed breaks an assumption that artifact's own launch
contract states. -/
theorem failing_probe_violates_stated {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {a : AssumptionsCheck} (ha : i.r.assumptionsCheck = some a) (hp : a.verdict = pass) :
    (∀ n ∈ a.baseFailing, violates i.r.baseline.launch.assumes n = true) ∧
    (∀ n ∈ a.candFailing, violates i.r.candidate.launch.assumes n = true) := by
  have := (assumptions_ok_spec (valid_assumptions (agree_valid h) ha)).2
  rw [hp] at this
  unfold asmVerdict at this
  split at this
  · rename_i hall
    simp only [Bool.and_eq_true, List.all_eq_true] at hall
    exact hall
  · simp [pass, fail] at this

/-- AGREE on a PASS receipt with a shape-assumptions section ⇒ that check
passed. -/
theorem pass_needs_assumptions_pass {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    (hp : i.r.verdict = pass) {a : AssumptionsCheck} (ha : i.r.assumptionsCheck = some a) :
    a.verdict = pass := by
  have hc : completePass i.r = true := by rw [← valid_completePass (agree_valid h), hp]; rfl
  simp only [completePass, ha, Bool.and_eq_true, beq_iff_eq] at hc
  exact hc.1.2

/-- AGREE ⇒ a gate-version-3 timing section comes with a shape-assumptions
section. -/
theorem agree_v3_has_assumptions {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {t : Timing} (ht : i.r.timing = some t) (hne : t.runs ≠ []) :
    i.r.assumptionsCheck.isSome = true := by
  have hs := valid_sections (agree_valid h)
  have he : t.runs.isEmpty = false := by cases hr : t.runs <;> simp_all
  unfold sectionsAgree at hs
  revert hs
  cases i.r.assumptionsCheck <;> cases checkVerdict i.r.checks "shape-assumptions" <;> simp [ht, he]

theorem step_fs_mono {i : Inputs} {s s₁ : St} {c : Check} (h : step i s c = some s₁) :
    ∀ f ∈ s.fs, f ∈ s₁.fs := (step_inv h).1

theorem run_fs_mono {i : Inputs} {cs : List Check} {s s' : St} (h : runChecks i cs s = some s') :
    ∀ f ∈ s.fs, f ∈ s'.fs := (run_inv h).1

/-- When the probes ran, every field the listed shape-assumptions check
adds is in the final field list. -/
theorem run_asm_fields {i : Inputs} {o : AsmObs} (ho : i.assumptions = .obs o) :
    ∀ {cs : List Check} {s s' : St}, runChecks i cs s = some s' →
      ∀ c ∈ cs, c.name = "shape-assumptions" → ∀ f ∈ asmFields i c o, f ∈ s'.fs
  | [], _, _, _, c, hc, _, _, _ => by simp at hc
  | c :: cs, s, s', h, c', hc', hn, f, hf => by
    simp only [runChecks, Option.bind_eq_some_iff] at h
    obtain ⟨s₁, h1, h2⟩ := h
    rcases List.mem_cons.mp hc' with rfl | hm
    · apply run_fs_mono h2
      unfold step at h1
      simp only [hn, ho] at h1
      simp (config := { decide := true }) only [ite_false, ite_true, Option.some.injEq] at h1
      subst h1
      exact List.mem_append_right _ hf
    · exact run_asm_fields ho h2 c' hm hn f hf

theorem checkVerdict_mem {cs : List Check} {name : String} (h : (checkVerdict cs name).isSome = true) :
    ∃ c ∈ cs, c.name = name := by
  simp only [checkVerdict, Option.isSome_map, List.find?_isSome] at h
  obtain ⟨c, hc, hn⟩ := h
  exact ⟨c, hc, by simpa using hn⟩

/-- AGREE with probes re-run ⇒ they failed at exactly the recorded sizes,
for each artifact. -/
theorem agree_probes_reproduced {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    {o : AsmObs} (ho : i.assumptions = .obs o) {a : AssumptionsCheck}
    (ha : i.r.assumptionsCheck = some a) :
    o.baseFailing = a.baseFailing ∧ o.candFailing = a.candFailing := by
  obtain ⟨_, s, hs, hall, -, -⟩ := verify_agree_pre h
  have hsec := valid_sections (agree_valid h)
  have hl : (checkVerdict i.r.checks "shape-assumptions").isSome = true := by
    unfold sectionsAgree at hsec
    revert hsec
    cases checkVerdict i.r.checks "shape-assumptions" <;> simp [ha]
  obtain ⟨c, hc, hn⟩ := checkVerdict_mem hl
  have hf := run_asm_fields ho hs c hc hn
  have hb := allAgree_mem hall (hf ("assumptions_check.results.baseline", o.baseFailing == a.baseFailing)
    (by simp [asmFields, ha]))
  have hc' := allAgree_mem hall (hf ("assumptions_check.results.candidate", o.candFailing == a.candFailing)
    (by simp [asmFields, ha]))
  exact ⟨by simpa using hb, by simpa using hc'⟩

/-- A reproduced timing status for a gate-version-3 section means this
verify re-timed in at least three runs. -/
theorem retimed_v3_runs {i : Inputs} {fs cl} (h : verify i = .agree fs cl) (hrep : cl.timing = .reproduced)
    {t : Timing} (ht : i.r.timing = some t) (hne : t.runs ≠ []) :
    ∃ o, i.timing = .obs o ∧ 3 ≤ o.runs.length := by
  obtain ⟨_, s, hs, ha, -, hcl⟩ := verify_agree_pre h
  obtain ⟨-, hr⟩ := status_reproduced (hcl ▸ hrep)
  obtain ⟨-, htr, -⟩ := run_inv hs
  rcases htr hr with h0 | ⟨c, -, -, o, ho, hf⟩
  · simp at h0
  · have he : t.runs.isEmpty = false := by cases hr' : t.runs <;> simp_all
    have := allAgree_mem ha (hf ("timing.runs", decide (3 ≤ o.runs.length))
      (by simp [timFields, ht, he]))
    exact ⟨o, ho, by simpa using this⟩

/-! ## The shape-assumptions claim status -/

theorem step_asm {i : Inputs} {s s₁ : St} {c : Check} (h : step i s c = some s₁) :
    s₁.asmRan = s.asmRan ∨ ∃ o, i.assumptions = .obs o := by
  unfold step at h
  split at h
  · split at h <;> simp at h <;> (try subst h) <;> simp
  · split at h
    · split at h <;> simp at h <;> (try subst h) <;> simp
    · split at h
      · split at h <;> simp at h <;> (try subst h) <;> simp_all
      · split at h
        · split at h <;> simp at h <;> (try subst h) <;> simp
        · simp at h

theorem run_asm {i : Inputs} : ∀ {cs : List Check} {s s' : St}, runChecks i cs s = some s' →
    s'.asmRan = s.asmRan ∨ ∃ o, i.assumptions = .obs o
  | [], s, s', h => by simp [runChecks] at h; subst h; simp
  | c :: cs, s, s', h => by
    simp only [runChecks, Option.bind_eq_some_iff] at h
    obtain ⟨s₁, h1, h2⟩ := h
    rcases run_asm h2 with e | e
    · rcases step_asm h1 with e' | e'
      · exact Or.inl (e.trans e')
      · exact Or.inr e'
    · exact Or.inr e

/-- A reproduced assumptions status means this verify ran the probes and
their failing sizes equal the recorded ones for both artifacts. -/
theorem asm_reproduced_means_probed {i : Inputs} {fs cl} (h : verify i = .agree fs cl)
    (hrep : cl.asm = .reproduced) :
    ∃ o a, i.assumptions = .obs o ∧ i.r.assumptionsCheck = some a ∧
      o.baseFailing = a.baseFailing ∧ o.candFailing = a.candFailing := by
  obtain ⟨_, s, hs, -, -, hcl⟩ := verify_agree_pre h
  obtain ⟨hp, hr⟩ := status_reproduced (hcl ▸ hrep)
  obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp hp
  rcases run_asm hs with e | ⟨o, ho⟩
  · simp [e] at hr
  · exact ⟨o, a, ho, ha, agree_probes_reproduced h ho ha⟩

/-- A runner that skips the probes (static mode) never yields a reproduced
assumptions status, whatever the outcome. -/
theorem asm_skip_never_reproduced {i : Inputs} (hs : i.assumptions = .skip) :
    ∀ fs cl, (verify i = .agree fs cl ∨ verify i = .disagree fs cl) → cl.asm ≠ .reproduced := by
  intro fs cl h
  unfold verify at h
  by_cases hp : allAgree (preFields i) = true
  · simp only [hp, Bool.not_true, Bool.false_eq_true, ite_false] at h
    cases hr : runChecks i i.r.checks ⟨preFields i, false, false, false⟩ with
    | none => rw [hr] at h; simp at h
    | some s =>
      have hk : s.asmRan = false := by
        rcases run_asm hr with e | ⟨o, ho⟩
        · exact e
        · rw [hs] at ho; cases ho
      rw [hr] at h
      have hcl : cl = claims i.r s := by
        simp only at h
        split at h <;> rcases h with h | h <;> simp at h <;> exact h.2.symm
      subst hcl
      simp only [claims, hk]
      exact status_not_ran
  · simp only [hp, Bool.not_false, ite_true] at h
    rcases h with h | h <;> simp at h
    rw [← h.2]
    exact status_not_ran

/-- "assumptions unverified (static)" is printed only after an AGREE whose
receipt has a shape-assumptions section the runner skipped. -/
theorem asm_static_line_means_skipped {i : Inputs}
    (h : asmLine i.r (verify i) = "assumptions unverified (static)") :
    ∃ fs cl, verify i = .agree fs cl ∧ cl.asm = .skipped := by
  generalize verify i = o at *
  cases o with
  | agree fs cl =>
    refine ⟨fs, cl, rfl, ?_⟩
    cases ha : cl.asm <;> simp [asmLine, ha] at h ⊢
    split at h <;> simp at h
  | _ => simp [asmLine] at h

/-- "assumptions stated, not checked" is printed only after an AGREE on a
receipt that states assumptions and has no shape-assumptions section. -/
theorem asm_stated_line_means_unchecked {i : Inputs}
    (h : asmLine i.r (verify i) = "assumptions stated, not checked") :
    i.r.assumptionsCheck = none ∧
      (i.r.baseline.launch.assumes ++ i.r.candidate.launch.assumes) ≠ [] := by
  generalize ho : verify i = o at *
  cases o with
  | agree fs cl =>
    obtain ⟨_, s, -, -, -, hcl⟩ := verify_agree_pre ho
    cases ha : cl.asm <;> simp [asmLine, ha] at h
    refine ⟨?_, by simpa using h⟩
    rw [hcl] at ha
    simp only [claims, status] at ha
    cases hc : i.r.assumptionsCheck
    · rfl
    · simp only [hc, Option.isSome_some, Bool.not_true, Bool.false_eq_true, ite_false] at ha
      split at ha
      · simp at ha
      · split at ha <;> simp at ha
  | _ => simp [asmLine] at h

/-! ## Totality and determinism

`verify` is a Lean function, so it is total and deterministic by
construction: it is defined without `partial`, `unsafe` or axioms. The two
theorems below only restate that; whether the Go code panics is tested, not
proved (FuzzVerify). -/

theorem verify_total (i : Inputs) : ∃ o, verify i = o := ⟨_, rfl⟩

theorem verify_deterministic {i j : Inputs} (h : i = j) : verify i = verify j := h ▸ rfl

end ReceiptModel
