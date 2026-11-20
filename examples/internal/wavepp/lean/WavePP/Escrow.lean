import WavePP.Model

/-!
# WavePP Escrow-Covers-Admitted Invariant Proofs

Proves that every operation of the WavePP admission model (`init`, `substitute`,
`admit`, `materializeStage`, `cancel`, `finish`, `evictStage`, `evictTree`)
preserves `SystemGood`, and therefore every reachable state satisfies:

- `stageGood_escrow_covers_admitted` / `escrow_covers_admitted_run`:
  `st.floor + sumAdmittedSuffix σ.blockSize σ.reqs s ≤ st.freeBlocks + (allVictims st.escrows).length`
- `substituteAcquire_preserves_coverage`: during 2-phase victim substitution,
  after acquiring `v'` and BEFORE releasing `v`, coverage strictly holds above floor.
- `materialize_never_oom`: an admitted, unmaterialized request on stage `s`
  always has enough free + victim blocks to materialize without OOM.
- `drained_no_leaked_pins`: when `σ.reqs = []`, every stage has `escrows = []`
  and `leases = []` (no leaked pins or escrows).
-/

namespace WavePP

/-- Per-stage invariant for stage `s` under request set `reqs` and block size `B`. -/
structure StageGood (B : Nat) (reqs : List Req) (s : Nat) (st : StageState) : Prop where
  freeHeadroom : st.floor + sumFreeEscrow st.escrows ≤ st.freeBlocks
  victimsNodup : (allVictims st.escrows).Nodup
  victimsValid : ∀ v ∈ allVictims st.escrows,
    v ∈ st.cached ∧ v ∉ allLeased st.leases ∧ v ∉ allSeqShared st.seqs
  leasedCached : ∀ b ∈ allLeased st.leases, b ∈ st.cached
  escrowSumEq : sumEscrowTotal st.escrows = sumAdmittedSuffix B reqs s
  escrowIdsNodup : (st.escrows.map (·.reqId)).Nodup
  reqHasEscrow : ∀ r ∈ reqs, s ∉ r.matStages →
    ∃ e ∈ st.escrows, e.reqId = r.id ∧ e.freeCount + e.victims.length = suffixBlocks r.numTokens r.endpoint B
  escrowOwned : ∀ e ∈ st.escrows, ∃ r ∈ reqs, r.id = e.reqId ∧ s ∉ r.matStages
  leaseOwned : ∀ l ∈ st.leases, ∃ r ∈ reqs, r.id = l.reqId ∧ s ∉ r.matStages

/-- System-wide WavePP invariant across all `P` stages. -/
structure SystemGood (σ : SystemState) : Prop where
  blockSizePos : σ.blockSize > 0
  reqIdsNodup : (σ.reqs.map (·.id)).Nodup
  stagesGood : ∀ i (h : i < σ.stages.length), StageGood σ.blockSize σ.reqs i σ.stages[i]

/-! ### Core arithmetic & list helper lemmas -/

theorem eq_of_mem_nodup_map {α β : Type} {f : α → β} {xs : List α}
    (hnd : (xs.map f).Nodup) {x y : α} (hx : x ∈ xs) (hy : y ∈ xs) (hxy : f x = f y) :
    x = y := by
  induction xs with
  | nil => cases hx
  | cons z zs ih =>
    rw [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.mp hx with rfl | hx' <;> rcases List.mem_cons.mp hy with rfl | hy'
    · rfl
    · exact absurd (hxy ▸ List.mem_map_of_mem hy') hnd.1
    · exact absurd (hxy.symm ▸ List.mem_map_of_mem hx') hnd.1
    · exact ih hnd.2 hx' hy'

theorem sumEscrowTotal_eq (es : List EscrowEntry) :
    sumEscrowTotal es = sumFreeEscrow es + (allVictims es).length := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [sumEscrowTotal, sumFreeEscrow, allVictims, List.length_append]
    omega

/-- **Escrow-Covers-Admitted Inequality (PROVED):** On any valid stage,
`floor + Σ_{r ∈ admitted_s} N_suf(r, e_r) ≤ freeBlocks + |victims|`. -/
theorem stageGood_escrow_covers_admitted {B : Nat} {reqs : List Req} {s : Nat} {st : StageState}
    (h : StageGood B reqs s st) :
    st.floor + sumAdmittedSuffix B reqs s ≤ st.freeBlocks + (allVictims st.escrows).length := by
  have h1 := h.freeHeadroom
  have h2 := h.escrowSumEq
  have h3 := sumEscrowTotal_eq st.escrows
  omega

theorem mem_allVictims_iff {es : List EscrowEntry} {v : Nat} :
    v ∈ allVictims es ↔ ∃ e ∈ es, v ∈ e.victims := by
  induction es with
  | nil => simp [allVictims]
  | cons e rest ih =>
    simp only [allVictims, List.mem_append, List.mem_cons, ih]
    constructor
    · rintro (hv | ⟨e', he', hv⟩)
      · exact ⟨e, Or.inl rfl, hv⟩
      · exact ⟨e', Or.inr he', hv⟩
    · rintro ⟨e', (rfl | he'), hv⟩
      · exact Or.inl hv
      · exact Or.inr ⟨e', he', hv⟩

theorem mem_allLeased_iff {ls : List LeaseEntry} {b : Nat} :
    b ∈ allLeased ls ↔ ∃ l ∈ ls, b ∈ l.blocks := by
  induction ls with
  | nil => simp [allLeased]
  | cons l rest ih =>
    simp only [allLeased, List.mem_append, List.mem_cons, ih]
    constructor
    · rintro (hb | ⟨l', hl', hb⟩)
      · exact ⟨l, Or.inl rfl, hb⟩
      · exact ⟨l', Or.inr hl', hb⟩
    · rintro ⟨l', (rfl | hl'), hb⟩
      · exact Or.inl hb
      · exact Or.inr ⟨l', hl', hb⟩

theorem mem_allSeqShared_iff {qs : List SeqEntry} {b : Nat} :
    b ∈ allSeqShared qs ↔ ∃ q ∈ qs, b ∈ q.shared := by
  induction qs with
  | nil => simp [allSeqShared]
  | cons q rest ih =>
    simp only [allSeqShared, List.mem_append, List.mem_cons, ih]
    constructor
    · rintro (hb | ⟨q', hq', hb⟩)
      · exact ⟨q, Or.inl rfl, hb⟩
      · exact ⟨q', Or.inr hq', hb⟩
    · rintro ⟨q', (rfl | hq'), hb⟩
      · exact Or.inl hb
      · exact Or.inr ⟨q', hq', hb⟩

theorem filter_ne_length_of_mem_nodup {xs : List Nat} {v : Nat}
    (hnodup : xs.Nodup) (hmem : v ∈ xs) :
    (xs.filter (· != v)).length + 1 = xs.length := by
  induction xs with
  | nil => cases hmem
  | cons x rest ih =>
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨hxnot, hrest⟩
    simp only [List.filter_cons, List.length_cons]
    by_cases hxv : x = v
    · subst hxv
      simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      have hfilt : rest.filter (· != x) = rest := by
        apply List.filter_eq_self.mpr
        intro y hy
        simp only [bne_iff_ne]
        intro hyx
        exact hxnot (hyx ▸ hy)
      rw [hfilt]
    · have hne : (x != v) = true := bne_iff_ne.mpr hxv
      simp only [hne, ↓reduceIte, List.length_cons]
      have hvrest : v ∈ rest := by
        cases hmem with
        | head => exact absurd rfl hxv
        | tail _ h => exact h
      have hlen := ih hrest hvrest
      omega

theorem filter_ne_eq_self_of_not_mem {xs : List Nat} {v : Nat} (hnot : v ∉ xs) :
    xs.filter (· != v) = xs := by
  apply List.filter_eq_self.mpr
  intro y hy
  simp only [bne_iff_ne]
  intro hyx
  exact hnot (hyx ▸ hy)

theorem updateAt_length {α : Type} (idx : Nat) (f : α → α) (xs : List α) :
    (updateAt idx f xs).length = xs.length := by
  induction xs generalizing idx with
  | nil => simp [updateAt]
  | cons x xs ih =>
    cases idx with
    | zero => simp [updateAt]
    | succ k => simp [updateAt, ih]

theorem updateAt_getElem_eq {α : Type} (idx : Nat) (f : α → α) (xs : List α)
    (h : idx < xs.length) :
    (updateAt idx f xs)[idx]'(by rw [updateAt_length]; exact h) = f xs[idx] := by
  induction xs generalizing idx with
  | nil => cases h
  | cons x xs ih =>
    cases idx with
    | zero => simp [updateAt]
    | succ k =>
      simp only [updateAt, List.getElem_cons_succ]
      exact ih k (Nat.lt_of_succ_lt_succ h)

theorem updateAt_getElem_ne {α : Type} (idx i : Nat) (f : α → α) (xs : List α)
    (hi : i < xs.length) (hne : i ≠ idx) :
    (updateAt idx f xs)[i]'(by rw [updateAt_length]; exact hi) = xs[i] := by
  induction xs generalizing idx i with
  | nil => cases hi
  | cons x xs ih =>
    cases idx with
    | zero =>
      cases i with
      | zero => exact absurd rfl hne
      | succ j => simp [updateAt]
    | succ k =>
      cases i with
      | zero => simp [updateAt]
      | succ j =>
        simp only [updateAt, List.getElem_cons_succ]
        exact ih k j (Nat.lt_of_succ_lt_succ hi) (fun h => hne (congrArg Nat.succ h))

/-! ### `addFreeEscrow`, `addVictimEscrow`, `removeVictimEscrow` lemmas -/

theorem addFreeEscrow_map_reqId (ownerId : Nat) (es : List EscrowEntry) :
    (addFreeEscrow ownerId es).map (·.reqId) = es.map (·.reqId) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [addFreeEscrow]
    split
    · simp
    · simp [ih]

theorem addFreeEscrow_allVictims (ownerId : Nat) (es : List EscrowEntry) :
    allVictims (addFreeEscrow ownerId es) = allVictims es := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [addFreeEscrow]
    split
    · simp [allVictims]
    · simp [allVictims, ih]

theorem addFreeEscrow_sumFree (ownerId : Nat) (es : List EscrowEntry)
    (hmem : ownerId ∈ es.map (·.reqId)) :
    sumFreeEscrow (addFreeEscrow ownerId es) = sumFreeEscrow es + 1 := by
  induction es with
  | nil => cases hmem
  | cons e rest ih =>
    simp only [addFreeEscrow]
    by_cases h : e.reqId = ownerId
    · simp only [h, beq_self_eq_true, ↓reduceIte, sumFreeEscrow]
      omega
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne h
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, sumFreeEscrow]
      have hrest : ownerId ∈ rest.map (·.reqId) := by
        simp only [List.map_cons, List.mem_cons] at hmem
        rcases hmem with heq | hmem'
        · exact absurd heq.symm h
        · exact hmem'
      have := ih hrest
      omega

theorem addFreeEscrow_mem_iff {ownerId : Nat} {es : List EscrowEntry}
    (hnodup : (es.map (·.reqId)).Nodup) {e' : EscrowEntry} :
    e' ∈ addFreeEscrow ownerId es ↔
      (∃ e ∈ es, e.reqId = ownerId ∧ e' = { e with freeCount := e.freeCount + 1 }) ∨
      (e' ∈ es ∧ e'.reqId ≠ ownerId) := by
  induction es with
  | nil => simp [addFreeEscrow]
  | cons e rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [addFreeEscrow]
    by_cases heq : e.reqId = ownerId
    · have hbeq : (e.reqId == ownerId) = true := beq_iff_eq.mpr heq
      simp only [hbeq, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inl ⟨e, List.mem_cons_self, heq, rfl⟩
        · refine Or.inr ⟨List.mem_cons_of_mem e hmem, ?_⟩
          intro hrid
          exact hnot (heq ▸ hrid ▸ List.mem_map_of_mem hmem)
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact absurd (heq ▸ hxr ▸ List.mem_map_of_mem hxrest) hnot
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd heq hne
          · exact List.mem_cons_of_mem _ hxrest
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne heq
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inr ⟨List.mem_cons_self, heq⟩
        · rcases (ih hrest).mp hmem with ⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩
          · exact Or.inl ⟨x, List.mem_cons_of_mem e hx, hxr, rfl⟩
          · exact Or.inr ⟨List.mem_cons_of_mem e hx, hne⟩
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd hxr heq
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inl ⟨x, hxrest, hxr, rfl⟩))
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inr ⟨hxrest, hne⟩))

theorem addVictimEscrow_map_reqId (ownerId v' : Nat) (es : List EscrowEntry) :
    (addVictimEscrow ownerId v' es).map (·.reqId) = es.map (·.reqId) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [addVictimEscrow]
    split
    · simp
    · simp [ih]

theorem addVictimEscrow_sumFree (ownerId v' : Nat) (es : List EscrowEntry) :
    sumFreeEscrow (addVictimEscrow ownerId v' es) = sumFreeEscrow es := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [addVictimEscrow]
    split
    · simp [sumFreeEscrow]
    · simp [sumFreeEscrow, ih]

theorem addVictimEscrow_allVictims_mem (ownerId v' : Nat) (es : List EscrowEntry)
    (hmem : ownerId ∈ es.map (·.reqId)) :
    (∀ x, x ∈ allVictims (addVictimEscrow ownerId v' es) ↔ x = v' ∨ x ∈ allVictims es) ∧
    (allVictims (addVictimEscrow ownerId v' es)).length = (allVictims es).length + 1 := by
  induction es with
  | nil => cases hmem
  | cons e rest ih =>
    simp only [addVictimEscrow]
    by_cases h : e.reqId = ownerId
    · have hbeq : (e.reqId == ownerId) = true := beq_iff_eq.mpr h
      simp only [hbeq, ↓reduceIte, allVictims, List.cons_append]
      exact ⟨fun x => by simp only [List.mem_cons, List.mem_append],
        by simp only [List.length_cons, List.length_append]⟩
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne h
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, allVictims, List.mem_append, List.length_append]
      have hrest : ownerId ∈ rest.map (·.reqId) := by
        simp only [List.map_cons, List.mem_cons] at hmem
        rcases hmem with heq | hmem'
        · exact absurd heq.symm h
        · exact hmem'
      rcases ih hrest with ⟨ihmem, ihlen⟩
      refine ⟨fun x => ?_, by omega⟩
      rw [ihmem x]
      constructor
      · rintro (h1 | h2 | h3)
        · exact Or.inr (Or.inl h1)
        · exact Or.inl h2
        · exact Or.inr (Or.inr h3)
      · rintro (h1 | h2 | h3)
        · exact Or.inr (Or.inl h1)
        · exact Or.inl h2
        · exact Or.inr (Or.inr h3)

theorem addVictimEscrow_allVictims_nodup {ownerId v' : Nat} {es : List EscrowEntry}
    (hnodup : (allVictims es).Nodup) (hnot : v' ∉ allVictims es) :
    (allVictims (addVictimEscrow ownerId v' es)).Nodup := by
  induction es with
  | nil => simp [addVictimEscrow, allVictims]
  | cons e rest ih =>
    simp only [allVictims, List.nodup_append] at hnodup
    rcases hnodup with ⟨he, hrest, hdisj⟩
    simp only [allVictims, List.mem_append, not_or] at hnot
    rcases hnot with ⟨hvnot_e, hvnot_r⟩
    simp only [addVictimEscrow]
    split
    · simp only [allVictims, List.cons_append, List.nodup_cons, List.mem_append, not_or]
      refine ⟨⟨hvnot_e, hvnot_r⟩, ?_⟩
      exact List.nodup_append.mpr ⟨he, hrest, hdisj⟩
    · simp only [allVictims, List.nodup_append]
      refine ⟨he, ih hrest hvnot_r, ?_⟩
      intro a ha b hb
      by_cases hrest_mem : ownerId ∈ rest.map (·.reqId)
      · have hm := (addVictimEscrow_allVictims_mem ownerId v' rest hrest_mem).1 b |>.mp hb
        rcases hm with rfl | hb'
        · intro heq; exact hvnot_e (heq ▸ ha)
        · exact hdisj a ha b hb'
      · have hnoop : addVictimEscrow ownerId v' rest = rest := by
          clear ih he hrest hdisj hvnot_e hvnot_r a ha b hb
          induction rest with
          | nil => rfl
          | cons r rs ihr =>
            simp only [List.map_cons, List.mem_cons, not_or] at hrest_mem
            have hbeq : (r.reqId == ownerId) = false := beq_false_of_ne (Ne.symm hrest_mem.1)
            simp [addVictimEscrow, hbeq, ihr hrest_mem.2]
        rw [hnoop] at hb
        exact hdisj a ha b hb

theorem addVictimEscrow_mem_iff {ownerId v' : Nat} {es : List EscrowEntry}
    (hnodup : (es.map (·.reqId)).Nodup) {e' : EscrowEntry} :
    e' ∈ addVictimEscrow ownerId v' es ↔
      (∃ e ∈ es, e.reqId = ownerId ∧ e' = { e with victims := v' :: e.victims }) ∨
      (e' ∈ es ∧ e'.reqId ≠ ownerId) := by
  induction es with
  | nil => simp [addVictimEscrow]
  | cons e rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [addVictimEscrow]
    by_cases heq : e.reqId = ownerId
    · have hbeq : (e.reqId == ownerId) = true := beq_iff_eq.mpr heq
      simp only [hbeq, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inl ⟨e, List.mem_cons_self, heq, rfl⟩
        · refine Or.inr ⟨List.mem_cons_of_mem e hmem, ?_⟩
          intro hrid
          exact hnot (heq ▸ hrid ▸ List.mem_map_of_mem hmem)
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact absurd (heq ▸ hxr ▸ List.mem_map_of_mem hxrest) hnot
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd heq hne
          · exact List.mem_cons_of_mem _ hxrest
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne heq
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inr ⟨List.mem_cons_self, heq⟩
        · rcases (ih hrest).mp hmem with ⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩
          · exact Or.inl ⟨x, List.mem_cons_of_mem e hx, hxr, rfl⟩
          · exact Or.inr ⟨List.mem_cons_of_mem e hx, hne⟩
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd hxr heq
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inl ⟨x, hxrest, hxr, rfl⟩))
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inr ⟨hxrest, hne⟩))

theorem removeVictimEscrow_map_reqId (ownerId v : Nat) (es : List EscrowEntry) :
    (removeVictimEscrow ownerId v es).map (·.reqId) = es.map (·.reqId) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [removeVictimEscrow]
    split
    · simp
    · simp [ih]

theorem removeVictimEscrow_sumFree (ownerId v : Nat) (es : List EscrowEntry) :
    sumFreeEscrow (removeVictimEscrow ownerId v es) = sumFreeEscrow es := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [removeVictimEscrow]
    split
    · simp [sumFreeEscrow]
    · simp [sumFreeEscrow, ih]

theorem removeVictimEscrow_allVictims_eq_filter {ownerId v : Nat} {es : List EscrowEntry}
    (hnodup : (allVictims es).Nodup)
    (hown : ∃ e ∈ es, e.reqId = ownerId ∧ v ∈ e.victims)
    (hids : (es.map (·.reqId)).Nodup) :
    allVictims (removeVictimEscrow ownerId v es) = (allVictims es).filter (· != v) := by
  induction es with
  | nil => rcases hown with ⟨_, h, _⟩; cases h
  | cons e rest ih =>
    simp only [allVictims, List.nodup_append] at hnodup
    rcases hnodup with ⟨he, hrest, hdisj⟩
    rw [List.map_cons, List.nodup_cons] at hids
    rcases hids with ⟨hnotid, hrestids⟩
    simp only [removeVictimEscrow, allVictims, List.filter_append]
    by_cases heq : e.reqId = ownerId
    · have hbeq : (e.reqId == ownerId) = true := beq_iff_eq.mpr heq
      simp only [hbeq, ↓reduceIte, allVictims]
      have hvin_e : v ∈ e.victims := by
        rcases hown with ⟨x, hx, hxr, hvx⟩
        rcases List.mem_cons.mp hx with rfl | hxrest
        · exact hvx
        · exact absurd (heq ▸ hxr ▸ List.mem_map_of_mem hxrest) hnotid
      have hvnot_rest : v ∉ allVictims rest := fun h => hdisj v hvin_e v h rfl
      rw [filter_ne_eq_self_of_not_mem hvnot_rest]
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne heq
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, allVictims]
      have hown_rest : ∃ x ∈ rest, x.reqId = ownerId ∧ v ∈ x.victims := by
        rcases hown with ⟨x, hx, hxr, hvx⟩
        rcases List.mem_cons.mp hx with rfl | hxrest
        · exact absurd hxr heq
        · exact ⟨x, hxrest, hxr, hvx⟩
      have hvin_rest : v ∈ allVictims rest := by
        rcases hown_rest with ⟨x, hx, _, hvx⟩
        exact mem_allVictims_iff.mpr ⟨x, hx, hvx⟩
      have hvnot_e : v ∉ e.victims := fun h => hdisj v h v hvin_rest rfl
      rw [filter_ne_eq_self_of_not_mem hvnot_e, ih hrest hown_rest hrestids]

theorem removeVictimEscrow_mem_iff {ownerId v : Nat} {es : List EscrowEntry}
    (hnodup : (es.map (·.reqId)).Nodup) {e' : EscrowEntry} :
    e' ∈ removeVictimEscrow ownerId v es ↔
      (∃ e ∈ es, e.reqId = ownerId ∧ e' = { e with victims := e.victims.filter (· != v) }) ∨
      (e' ∈ es ∧ e'.reqId ≠ ownerId) := by
  induction es with
  | nil => simp [removeVictimEscrow]
  | cons e rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [removeVictimEscrow]
    by_cases heq : e.reqId = ownerId
    · have hbeq : (e.reqId == ownerId) = true := beq_iff_eq.mpr heq
      simp only [hbeq, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inl ⟨e, List.mem_cons_self, heq, rfl⟩
        · refine Or.inr ⟨List.mem_cons_of_mem e hmem, ?_⟩
          intro hrid
          exact hnot (heq ▸ hrid ▸ List.mem_map_of_mem hmem)
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact absurd (heq ▸ hxr ▸ List.mem_map_of_mem hxrest) hnot
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd heq hne
          · exact List.mem_cons_of_mem _ hxrest
    · have hbeq : (e.reqId == ownerId) = false := beq_false_of_ne heq
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      constructor
      · intro hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · exact Or.inr ⟨List.mem_cons_self, heq⟩
        · rcases (ih hrest).mp hmem with ⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩
          · exact Or.inl ⟨x, List.mem_cons_of_mem e hx, hxr, rfl⟩
          · exact Or.inr ⟨List.mem_cons_of_mem e hx, hne⟩
      · rintro (⟨x, hx, hxr, rfl⟩ | ⟨hx, hne⟩)
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact absurd hxr heq
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inl ⟨x, hxrest, hxr, rfl⟩))
        · rcases List.mem_cons.mp hx with rfl | hxrest
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem e ((ih hrest).mpr (Or.inr ⟨hxrest, hne⟩))

theorem removeVictimEscrow_allVictims_subset {ownerId v : Nat} {es : List EscrowEntry} {w : Nat}
    (hw : w ∈ allVictims (removeVictimEscrow ownerId v es)) :
    w ∈ allVictims es := by
  induction es with
  | nil => simp [removeVictimEscrow, allVictims] at hw
  | cons z zs ih =>
    simp only [removeVictimEscrow] at hw
    split at hw
    · simp only [allVictims, List.mem_append] at hw ⊢
      rcases hw with h1 | h2
      · exact Or.inl (List.mem_filter.mp h1).1
      · exact Or.inr h2
    · simp only [allVictims, List.mem_append] at hw ⊢
      rcases hw with h1 | h2
      · exact Or.inl h1
      · exact Or.inr (ih h2)

theorem nodup_of_mem_allVictims {es : List EscrowEntry} (h : (allVictims es).Nodup)
    {e : EscrowEntry} (he : e ∈ es) : e.victims.Nodup := by
  induction es with
  | nil => cases he
  | cons x rest ih =>
    simp only [allVictims, List.nodup_append] at h
    rcases List.mem_cons.mp he with rfl | hrest
    · exact h.1
    · exact ih h.2.1 hrest

/-! ### Victim substitution theorems (Phase 1 acquire-before-release & Phase 2 release) -/

theorem pickVictim_spec {st : StageState} {exclude : List Nat} {v : Nat}
    (hp : pickVictim st exclude = some v) :
    v ∈ st.cached ∧ v ∉ exclude ∧ v ∉ allVictims st.escrows ∧
    v ∉ allLeased st.leases ∧ v ∉ allSeqShared st.seqs := by
  unfold pickVictim at hp
  have hmem := List.mem_of_find?_eq_some hp
  have hpred := List.find?_some hp
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hpred
  exact ⟨hmem, hpred.1.1.1, hpred.1.1.2, hpred.1.2, hpred.2⟩

theorem findVictimOwner_some {es : List EscrowEntry} {v ownerId : Nat}
    (hf : findVictimOwner es v = some ownerId) :
    ∃ e ∈ es, e.reqId = ownerId ∧ v ∈ e.victims := by
  unfold findVictimOwner at hf
  cases h : es.find? (fun e => decide (v ∈ e.victims)) with
  | none => rw [h] at hf; cases hf
  | some e =>
    rw [h] at hf
    dsimp only at hf
    injection hf with hEq
    have hpred := List.find?_some h
    exact ⟨e, List.mem_of_find?_eq_some h, hEq, of_decide_eq_true hpred⟩

theorem findVictimOwner_none {es : List EscrowEntry} {v : Nat}
    (hf : findVictimOwner es v = none) :
    v ∉ allVictims es := by
  unfold findVictimOwner at hf
  cases h : es.find? (fun e => decide (v ∈ e.victims)) with
  | some e => rw [h] at hf; cases hf
  | none =>
    intro hmem
    rcases mem_allVictims_iff.mp hmem with ⟨e, he, hv⟩
    have := List.find?_eq_none.mp h e he
    simp [hv] at this

/-- **Acquire-Before-Release Intermediate Coverage Theorem (PROVED):**
After Phase 1 (`substituteAcquire`) succeeds — BEFORE the original victim `v`
is released — the owner's escrow temporarily covers `N_suf + 1`, total coverage
is `sumAdmittedSuffix + 1`, the capacity floor holds, and every victim remains
distinct and unpinned. -/
theorem substituteAcquire_preserves_coverage {B s : Nat} {reqs : List Req}
    {st st1 : StageState} {ownerId : Nat} {exclude : List Nat}
    (hg : StageGood B reqs s st)
    (hown : ownerId ∈ st.escrows.map (·.reqId))
    (hsub : substituteAcquire st ownerId exclude = some st1) :
    st1.floor + sumFreeEscrow st1.escrows ≤ st1.freeBlocks ∧
    sumEscrowTotal st1.escrows = sumAdmittedSuffix B reqs s + 1 ∧
    st1.floor + sumAdmittedSuffix B reqs s + 1 ≤ st1.freeBlocks + (allVictims st1.escrows).length ∧
    (allVictims st1.escrows).Nodup ∧
    (∀ v ∈ allVictims st1.escrows, v ∈ st1.cached ∧ v ∉ allLeased st1.leases ∧ v ∉ allSeqShared st1.seqs) := by
  unfold substituteAcquire at hsub
  split at hsub
  · rename_i hlt
    injection hsub with hEq; subst hEq
    have hsf := addFreeEscrow_sumFree ownerId st.escrows hown
    have hav := addFreeEscrow_allVictims ownerId st.escrows
    have htot := sumEscrowTotal_eq (addFreeEscrow ownerId st.escrows)
    have htot0 := sumEscrowTotal_eq st.escrows
    have hsum0 := hg.escrowSumEq
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · dsimp only; rw [hsf]; omega
    · dsimp only; rw [htot, hsf, hav]; omega
    · dsimp only; rw [hav]; omega
    · dsimp only; rw [hav]; exact hg.victimsNodup
    · dsimp only; rw [hav]; exact hg.victimsValid
  · cases hp : pickVictim st exclude with
    | none => rw [hp] at hsub; cases hsub
    | some v' =>
      rw [hp] at hsub
      dsimp only at hsub
      injection hsub with hEq; subst hEq
      have hspec := pickVictim_spec hp
      have hsf := addVictimEscrow_sumFree ownerId v' st.escrows
      have hav := addVictimEscrow_allVictims_mem ownerId v' st.escrows hown
      have hnodup := addVictimEscrow_allVictims_nodup (ownerId := ownerId) hg.victimsNodup hspec.2.2.1
      have htot := sumEscrowTotal_eq (addVictimEscrow ownerId v' st.escrows)
      have htot0 := sumEscrowTotal_eq st.escrows
      have hsum0 := hg.escrowSumEq
      have hfr := hg.freeHeadroom
      refine ⟨?_, ?_, ?_, hnodup, ?_⟩
      · dsimp only; rw [hsf]; exact hfr
      · dsimp only; rw [htot, hsf, hav.2]; omega
      · dsimp only; rw [hav.2]; omega
      · intro w hw
        dsimp only at hw ⊢
        rcases (hav.1 w).mp hw with rfl | hw0
        · exact ⟨hspec.1, hspec.2.2.2.1, hspec.2.2.2.2⟩
        · exact hg.victimsValid w hw0

/-- **Victim Substitution Preserves `StageGood` (PROVED):** `substituteOne`
preserves every field of `StageGood` and leaves `victim ∉ allVictims st'`. -/
theorem substituteOne_preserves_stageGood {B s : Nat} {reqs : List Req}
    {st st' : StageState} {victim : Nat} {exclude : List Nat}
    (hg : StageGood B reqs s st)
    (hsub : substituteOne st victim exclude = some st') :
    StageGood B reqs s st' ∧ victim ∉ allVictims st'.escrows ∧
    st'.cached = st.cached ∧ st'.leases = st.leases ∧ st'.seqs = st.seqs ∧
    st'.freeBlocks = st.freeBlocks ∧ st'.floor = st.floor := by
  unfold substituteOne at hsub
  cases hf : findVictimOwner st.escrows victim with
  | none =>
    rw [hf] at hsub; dsimp only at hsub
    injection hsub with hEq; subst hEq
    exact ⟨hg, findVictimOwner_none hf, rfl, rfl, rfl, rfl, rfl⟩
  | some ownerId =>
    rw [hf] at hsub; dsimp only at hsub
    rcases findVictimOwner_some hf with ⟨e0, he0, hrid0, hv0⟩
    have hownMem : ownerId ∈ st.escrows.map (·.reqId) := hrid0 ▸ List.mem_map_of_mem he0
    cases ha : substituteAcquire st ownerId (victim :: exclude) with
    | none => rw [ha] at hsub; dsimp only at hsub; cases hsub
    | some st1 =>
      rw [ha] at hsub; dsimp only at hsub
      split at hsub
      · rename_i hfloor1
        injection hsub with hEq; subst hEq
        have hacq := substituteAcquire_preserves_coverage hg hownMem ha
        have hst1_fields : st1.cached = st.cached ∧ st1.leases = st.leases ∧
            st1.seqs = st.seqs ∧ st1.freeBlocks = st.freeBlocks ∧ st1.floor = st.floor ∧
            st1.escrows.map (·.reqId) = st.escrows.map (·.reqId) ∧
            (∃ e1 ∈ st1.escrows, e1.reqId = ownerId ∧ victim ∈ e1.victims) ∧
            (∀ e1 ∈ st1.escrows, ∃ e ∈ st.escrows, e.reqId = e1.reqId ∧
              (if e.reqId = ownerId then
                 e1.freeCount + e1.victims.length = e.freeCount + e.victims.length + 1 ∧
                 victim ∈ e1.victims
               else
                 e1 = e)) ∧
            (∀ e ∈ st.escrows, ∃ e1 ∈ st1.escrows, e1.reqId = e.reqId ∧
              (if e.reqId = ownerId then
                 e1.freeCount + e1.victims.length = e.freeCount + e.victims.length + 1 ∧
                 victim ∈ e1.victims
               else
                 e1 = e)) := by
          unfold substituteAcquire at ha
          split at ha
          · injection ha with h1; subst h1
            refine ⟨rfl, rfl, rfl, rfl, rfl, addFreeEscrow_map_reqId ownerId st.escrows, ?_, ?_, ?_⟩
            · refine ⟨{ e0 with freeCount := e0.freeCount + 1 }, ?_, hrid0, hv0⟩
              exact (addFreeEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inl ⟨e0, he0, hrid0, rfl⟩)
            · intro e1 he1
              rcases (addFreeEscrow_mem_iff hg.escrowIdsNodup).mp he1 with ⟨e, he, hrid, rfl⟩ | ⟨he, hne⟩
              · have he_eq : e = e0 := eq_of_mem_nodup_map hg.escrowIdsNodup he he0 (hrid.trans hrid0.symm)
                subst he_eq
                exact ⟨e, he, rfl, by simp [hrid, hv0]; omega⟩
              · exact ⟨e1, he, rfl, by simp [hne]⟩
            · intro e he
              by_cases hrid : e.reqId = ownerId
              · have he_eq : e = e0 := eq_of_mem_nodup_map hg.escrowIdsNodup he he0 (hrid.trans hrid0.symm)
                subst he_eq
                refine ⟨{ e with freeCount := e.freeCount + 1 },
                  (addFreeEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inl ⟨e, he, hrid, rfl⟩),
                  rfl, by simp [hrid, hv0]; omega⟩
              · exact ⟨e, (addFreeEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inr ⟨he, hrid⟩),
                  rfl, by simp [hrid]⟩
          · cases hp : pickVictim st (victim :: exclude) with
            | none => rw [hp] at ha; dsimp only at ha; cases ha
            | some v' =>
              rw [hp] at ha; dsimp only at ha; injection ha with h1; subst h1
              refine ⟨rfl, rfl, rfl, rfl, rfl, addVictimEscrow_map_reqId ownerId v' st.escrows, ?_, ?_, ?_⟩
              · refine ⟨{ e0 with victims := v' :: e0.victims }, ?_, hrid0, List.mem_cons_of_mem v' hv0⟩
                exact (addVictimEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inl ⟨e0, he0, hrid0, rfl⟩)
              · intro e1 he1
                rcases (addVictimEscrow_mem_iff hg.escrowIdsNodup).mp he1 with ⟨e, he, hrid, rfl⟩ | ⟨he, hne⟩
                · have he_eq : e = e0 := eq_of_mem_nodup_map hg.escrowIdsNodup he he0 (hrid.trans hrid0.symm)
                  subst he_eq
                  exact ⟨e, he, rfl, by simp [hrid, List.mem_cons_of_mem v' hv0]; omega⟩
                · exact ⟨e1, he, rfl, by simp [hne]⟩
              · intro e he
                by_cases hrid : e.reqId = ownerId
                · have he_eq : e = e0 := eq_of_mem_nodup_map hg.escrowIdsNodup he he0 (hrid.trans hrid0.symm)
                  subst he_eq
                  refine ⟨{ e with victims := v' :: e.victims },
                    (addVictimEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inl ⟨e, he, hrid, rfl⟩),
                    rfl, by simp [hrid, List.mem_cons_of_mem v' hv0]; omega⟩
                · exact ⟨e, (addVictimEscrow_mem_iff hg.escrowIdsNodup).mpr (Or.inr ⟨he, hrid⟩),
                    rfl, by simp [hrid]⟩
        rcases hst1_fields with ⟨hc1, hl1, hs1, hf1, hfl1, hids1, hown1, hmap1, hmap1'⟩
        have hidsNodup1 : (st1.escrows.map (·.reqId)).Nodup := hids1 ▸ hg.escrowIdsNodup
        have hav_eq := removeVictimEscrow_allVictims_eq_filter hacq.2.2.2.1 hown1 hidsNodup1
        have hvin1 : victim ∈ allVictims st1.escrows := by
          rcases hown1 with ⟨e1, he1, _, hv1⟩
          exact mem_allVictims_iff.mpr ⟨e1, he1, hv1⟩
        have hlen_filt := filter_ne_length_of_mem_nodup hacq.2.2.2.1 hvin1
        have hsf_rel := removeVictimEscrow_sumFree ownerId victim st1.escrows
        have htot_rel := sumEscrowTotal_eq (removeVictimEscrow ownerId victim st1.escrows)
        have htot_1 := sumEscrowTotal_eq st1.escrows
        refine ⟨?_, ?_, hc1, hl1, hs1, hf1, hfl1⟩
        · refine {
            freeHeadroom := by
              simp only [substituteRelease, hsf_rel]
              exact hfloor1
            victimsNodup := by
              simp only [substituteRelease, hav_eq]
              exact hacq.2.2.2.1.filter _
            victimsValid := by
              intro w hw
              simp only [substituteRelease, hav_eq, List.mem_filter] at hw
              exact hacq.2.2.2.2 w hw.1
            leasedCached := by
              simp only [substituteRelease, hc1, hl1]
              exact hg.leasedCached
            escrowSumEq := by
              simp only [substituteRelease, htot_rel, hsf_rel, hav_eq]
              have hsum1 := hacq.2.1
              omega
            escrowIdsNodup := by
              simp only [substituteRelease, removeVictimEscrow_map_reqId]
              exact hidsNodup1
            reqHasEscrow := by
              intro r hr hnotmat
              rcases hg.reqHasEscrow r hr hnotmat with ⟨e, he, hrid, hcnt⟩
              rcases hmap1' e he with ⟨e1, he1, hrid1, hprop⟩
              by_cases ho : e.reqId = ownerId
              · simp only [ho, ↓reduceIte] at hprop
                have hnd_e1 := nodup_of_mem_allVictims hacq.2.2.2.1 he1
                have hfl := filter_ne_length_of_mem_nodup hnd_e1 hprop.2
                refine ⟨{ e1 with victims := e1.victims.filter (· != victim) },
                  (removeVictimEscrow_mem_iff hidsNodup1).mpr (Or.inl ⟨e1, he1, hrid1 ▸ ho, rfl⟩),
                  hrid1.trans hrid, ?_⟩
                dsimp only; omega
              · simp only [ho, ↓reduceIte] at hprop
                subst hprop
                refine ⟨e1, (removeVictimEscrow_mem_iff hidsNodup1).mpr (Or.inr ⟨he1, ho⟩), hrid, hcnt⟩
            escrowOwned := by
              intro e2 he2
              rcases (removeVictimEscrow_mem_iff hidsNodup1).mp he2 with ⟨e1, he1, _, rfl⟩ | ⟨he1, _⟩
              · rcases hmap1 e1 he1 with ⟨e, he, hre, _⟩
                have := hg.escrowOwned e he
                simpa [hre] using this
              · rcases hmap1 e2 he1 with ⟨e, he, hre, _⟩
                have := hg.escrowOwned e he
                simpa [hre] using this
            leaseOwned := by
              simp only [substituteRelease, hl1]
              exact hg.leaseOwned
          }
        · intro hmem
          simp [substituteRelease, hav_eq] at hmem
      · cases hsub

theorem substituteMany_preserves_not_victim {lids exclude : List Nat} {lid : Nat}
    {a b : StageState}
    (hs : substituteMany a lids exclude = some b)
    (hex : lid ∈ exclude)
    (hna : lid ∉ allVictims a.escrows) :
    lid ∉ allVictims b.escrows := by
  induction lids generalizing a with
  | nil =>
    simp only [substituteMany] at hs
    injection hs with hEq; subst hEq
    exact hna
  | cons y ys ih =>
    simp only [substituteMany] at hs
    cases hy1 : substituteOne a y exclude with
    | none => rw [hy1] at hs; dsimp only at hs; cases hs
    | some a1 =>
      rw [hy1] at hs; dsimp only at hs
      apply ih hs
      unfold substituteOne at hy1
      cases hfy : findVictimOwner a.escrows y with
      | none => rw [hfy] at hy1; dsimp only at hy1; injection hy1 with hEq; subst hEq; exact hna
      | some oid =>
        rw [hfy] at hy1; dsimp only at hy1
        cases hay : substituteAcquire a oid (y :: exclude) with
        | none => rw [hay] at hy1; dsimp only at hy1; cases hy1
        | some a0 =>
          rw [hay] at hy1; dsimp only at hy1
          split at hy1
          · injection hy1 with hEq; subst hEq
            intro hmem
            have hmem0 : lid ∈ allVictims a0.escrows := removeVictimEscrow_allVictims_subset hmem
            unfold substituteAcquire at hay
            split at hay
            · injection hay with hEq0; subst hEq0
              rw [addFreeEscrow_allVictims] at hmem0
              exact hna hmem0
            · cases hpy : pickVictim a (y :: exclude) with
              | none => rw [hpy] at hay; dsimp only at hay; cases hay
              | some v' =>
                rw [hpy] at hay; dsimp only at hay; injection hay with hEq0; subst hEq0
                have hsp := pickVictim_spec hpy
                rcases findVictimOwner_some hfy with ⟨e0, he0, hrid0, _⟩
                have hoidm : oid ∈ a.escrows.map (·.reqId) := hrid0 ▸ List.mem_map_of_mem he0
                rcases (addVictimEscrow_allVictims_mem oid v' a.escrows hoidm).1 lid |>.mp hmem0 with rfl | hmemA
                · exact hsp.2.1 (List.mem_cons_of_mem y hex)
                · exact hna hmemA
          · cases hy1

theorem substituteMany_preserves_stageGood {B s : Nat} {reqs : List Req}
    {st st' : StageState} {lids exclude : List Nat}
    (hg : StageGood B reqs s st)
    (hsub : substituteMany st lids exclude = some st')
    (hinc : ∀ x ∈ lids, x ∈ exclude) :
    StageGood B reqs s st' ∧ (∀ x ∈ lids, x ∉ allVictims st'.escrows) ∧
    st'.cached = st.cached ∧ st'.leases = st.leases ∧ st'.seqs = st.seqs ∧
    st'.freeBlocks = st.freeBlocks ∧ st'.floor = st.floor := by
  induction lids generalizing st with
  | nil =>
    simp only [substituteMany] at hsub
    injection hsub with hEq; subst hEq
    exact ⟨hg, fun _ h => absurd h List.not_mem_nil, rfl, rfl, rfl, rfl, rfl⟩
  | cons lid rest ih =>
    simp only [substituteMany] at hsub
    cases h1 : substituteOne st lid exclude with
    | none => rw [h1] at hsub; dsimp only at hsub; cases hsub
    | some st1 =>
      rw [h1] at hsub; dsimp only at hsub
      rcases substituteOne_preserves_stageGood hg h1 with ⟨hg1, hnot1, hc1, hl1, hs1, hf1, hfl1⟩
      have hincRest : ∀ x ∈ rest, x ∈ exclude := fun x hx => hinc x (List.mem_cons_of_mem lid hx)
      rcases ih hg1 hsub hincRest with ⟨hg2, hnotRest, hc2, hl2, hs2, hf2, hfl2⟩
      refine ⟨hg2, ?_, hc2.trans hc1, hl2.trans hl1, hs2.trans hs1, hf2.trans hf1, hfl2.trans hfl1⟩
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hxrest
      · exact substituteMany_preserves_not_victim hsub (hinc x List.mem_cons_self) hnot1
      · exact hnotRest x hxrest

/-! ### `pickVictims` and `admitStage` theorems -/

theorem pickVictims_spec {st : StageState} {k : Nat} {exclude picked : List Nat}
    (hp : pickVictims st k exclude = some picked) :
    picked.length = k ∧ picked.Nodup ∧
    (∀ v ∈ picked, v ∈ st.cached ∧ v ∉ exclude ∧ v ∉ allVictims st.escrows ∧
      v ∉ allLeased st.leases ∧ v ∉ allSeqShared st.seqs) := by
  induction k generalizing exclude picked with
  | zero =>
    simp only [pickVictims] at hp
    injection hp with hEq; subst hEq
    exact ⟨rfl, List.nodup_nil, fun _ h => by cases h⟩
  | succ k' ih =>
    simp only [pickVictims] at hp
    cases h1 : pickVictim st exclude with
    | none => rw [h1] at hp; dsimp only at hp; cases hp
    | some v =>
      rw [h1] at hp; dsimp only at hp
      cases h2 : pickVictims st k' (v :: exclude) with
      | none => rw [h2] at hp; dsimp only at hp; cases hp
      | some rest =>
        rw [h2] at hp; dsimp only at hp
        injection hp with hEq; subst hEq
        have hs1 := pickVictim_spec h1
        rcases ih h2 with ⟨hlen, hnd, hall⟩
        refine ⟨by simp [hlen], List.nodup_cons.mpr ⟨?_, hnd⟩, ?_⟩
        · intro hv
          exact (hall v hv).2.1 List.mem_cons_self
        · intro w hw
          rcases List.mem_cons.mp hw with rfl | hw'
          · exact hs1
          · have hwspec := hall w hw'
            exact ⟨hwspec.1, fun hm => hwspec.2.1 (List.mem_cons_of_mem v hm),
              hwspec.2.2.1, hwspec.2.2.2.1, hwspec.2.2.2.2⟩

theorem admitStage_preserves_stageGood {B s reqId numTokens endpoint : Nat}
    {reqs : List Req} {st st' : StageState} {leased : List Nat}
    (hg : StageGood B reqs s st)
    (hfresh : reqId ∉ reqs.map (·.id))
    (hadm : admitStage st reqId (suffixBlocks numTokens endpoint B) leased = some st') :
    StageGood B (Req.mk reqId numTokens endpoint [] :: reqs) s st' := by
  unfold admitStage at hadm
  split at hadm
  · rename_i hlc
    have hleasedCached : ∀ b ∈ leased, b ∈ st.cached := of_decide_eq_true hlc
    cases hsub : substituteMany st leased leased with
    | none => rw [hsub] at hadm; dsimp only at hadm; cases hadm
    | some st1 =>
      rw [hsub] at hadm; dsimp only at hadm
      rcases substituteMany_preserves_stageGood hg hsub (fun _ h => h) with
        ⟨hg1, hnotVic, hc1, hl1, hs1, hf1, hfl1⟩
      unfold reserveEscrow at hadm
      split at hadm
      · cases hadm
      · rename_i hnotgt
        dsimp only at hadm
        cases hpv : pickVictims st1 (suffixBlocks numTokens endpoint B -
            Nat.min (suffixBlocks numTokens endpoint B)
              (st1.freeBlocks - (st1.floor + sumFreeEscrow st1.escrows))) leased with
        | none => rw [hpv] at hadm; dsimp only at hadm; cases hadm
        | some picked =>
          rw [hpv] at hadm; dsimp only at hadm
          injection hadm with hEq; subst hEq
          rcases pickVictims_spec hpv with ⟨hplen, hpnd, hpall⟩
          have hfreshEsc : reqId ∉ st1.escrows.map (·.reqId) := by
            intro hm
            rcases List.mem_map.mp hm with ⟨e, he, hrid⟩
            rcases hg1.escrowOwned e he with ⟨r, hr, hreq, _⟩
            exact hfresh (hrid ▸ hreq ▸ List.mem_map_of_mem hr)
          have hmin_le1 : Nat.min (suffixBlocks numTokens endpoint B)
              (st1.freeBlocks - (st1.floor + sumFreeEscrow st1.escrows)) ≤
              suffixBlocks numTokens endpoint B := Nat.min_le_left _ _
          have hmin_le2 : Nat.min (suffixBlocks numTokens endpoint B)
              (st1.freeBlocks - (st1.floor + sumFreeEscrow st1.escrows)) ≤
              st1.freeBlocks - (st1.floor + sumFreeEscrow st1.escrows) := Nat.min_le_right _ _
          refine {
            freeHeadroom := by
              dsimp only
              simp only [sumFreeEscrow]
              have hfr := hg1.freeHeadroom
              omega
            victimsNodup := by
              dsimp only
              simp only [allVictims, List.nodup_append]
              refine ⟨hpnd, hg1.victimsNodup, ?_⟩
              intro a ha b hb heq
              subst heq
              exact (hpall a ha).2.2.1 hb
            victimsValid := by
              intro v hv
              dsimp only at hv ⊢
              simp only [allVictims, allLeased, List.mem_append] at hv ⊢
              rcases hv with hvp | hvo
              · have hs := hpall v hvp
                exact ⟨hs.1, fun h => by rcases h with h1 | h2; exact hs.2.1 h1; exact hs.2.2.2.1 h2, hs.2.2.2.2⟩
              · have hs := hg1.victimsValid v hvo
                refine ⟨hs.1, fun h => ?_, hs.2.2⟩
                rcases h with h1 | h2
                · exact hnotVic v h1 hvo
                · exact hs.2.1 h2
            leasedCached := by
              intro b hb
              dsimp only at hb ⊢
              simp only [allLeased, List.mem_append] at hb
              rcases hb with hbl | hbo
              · exact hc1 ▸ hleasedCached b hbl
              · exact hg1.leasedCached b hbo
            escrowSumEq := by
              dsimp only
              simp only [sumEscrowTotal, sumAdmittedSuffix, List.not_mem_nil, ↓reduceIte]
              have hsum1 := hg1.escrowSumEq
              omega
            escrowIdsNodup := by
              dsimp only
              simp only [List.map_cons, List.nodup_cons]
              exact ⟨hfreshEsc, hg1.escrowIdsNodup⟩
            reqHasEscrow := by
              intro r hr hnotmat
              dsimp only
              rcases List.mem_cons.mp hr with rfl | hr0
              · refine ⟨EscrowEntry.mk reqId _ picked, List.mem_cons_self, rfl, ?_⟩
                dsimp only; omega
              · rcases hg1.reqHasEscrow r hr0 hnotmat with ⟨e, he, hrid, hcnt⟩
                exact ⟨e, List.mem_cons_of_mem _ he, hrid, hcnt⟩
            escrowOwned := by
              intro e he
              dsimp only at he
              rcases List.mem_cons.mp he with rfl | he0
              · exact ⟨Req.mk reqId numTokens endpoint [], List.mem_cons_self, rfl, List.not_mem_nil⟩
              · rcases hg1.escrowOwned e he0 with ⟨r, hr, hrid, hnm⟩
                exact ⟨r, List.mem_cons_of_mem _ hr, hrid, hnm⟩
            leaseOwned := by
              intro l hl
              dsimp only at hl
              rcases List.mem_cons.mp hl with rfl | hl0
              · exact ⟨Req.mk reqId numTokens endpoint [], List.mem_cons_self, rfl, List.not_mem_nil⟩
              · rcases hg1.leaseOwned l hl0 with ⟨r, hr, hrid, hnm⟩
                exact ⟨r, List.mem_cons_of_mem _ hr, hrid, hnm⟩
          }
  · cases hadm

/-! ### Helper for `List.mapM` over `Option` -/

theorem mapM_option_spec {α β : Type} {f : α → Option β} {xs : List α} {ys : List β}
    (hm : xs.mapM f = some ys) :
    ∃ hlen : ys.length = xs.length,
      ∀ i (h : i < xs.length), f xs[i] = some (ys[i]'(hlen ▸ h)) := by
  induction xs generalizing ys with
  | nil =>
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at hm
    subst hm
    exact ⟨rfl, fun _ h => by cases h⟩
  | cons x rest ih =>
    simp only [List.mapM_cons, bind, Option.bind] at hm
    cases hx : f x with
    | none => rw [hx] at hm; cases hm
    | some y =>
      rw [hx] at hm
      cases hrest : rest.mapM f with
      | none => rw [hrest] at hm; cases hm
      | some ys' =>
        rw [hrest] at hm
        simp only [Option.pure_def, Option.some.injEq] at hm
        subst hm
        rcases ih hrest with ⟨hlen, hget⟩
        refine ⟨by simp [hlen], fun i hi => ?_⟩
        cases i with
        | zero => exact hx
        | succ k => exact hget k (Nat.lt_of_succ_lt_succ hi)

/-! ### System-level preservation theorems -/

/-- `SystemState.init` satisfies `SystemGood` whenever `B > 0` and every stage
has `floor ≤ totalBlocks`. -/
theorem good_init (B : Nat) (hB : B > 0) (caps : List (Nat × Nat))
    (hcaps : ∀ c ∈ caps, c.2 ≤ c.1) :
    SystemGood (SystemState.init B caps) := by
  refine {
    blockSizePos := hB
    reqIdsNodup := List.nodup_nil
    stagesGood := fun i hi => ?_
  }
  simp only [SystemState.init, List.length_map] at hi
  simp only [SystemState.init, List.getElem_map]
  have hmem : caps[i] ∈ caps := List.getElem_mem hi
  have hfl : caps[i].2 ≤ caps[i].1 := hcaps caps[i] hmem
  exact {
    freeHeadroom := by simp [StageState.init, sumFreeEscrow, hfl]
    victimsNodup := by simp [StageState.init, allVictims]
    victimsValid := by intro v hv; simp [StageState.init, allVictims] at hv
    leasedCached := by intro b hb; simp [StageState.init, allLeased] at hb
    escrowSumEq := by simp [StageState.init, sumEscrowTotal, sumAdmittedSuffix]
    escrowIdsNodup := by simp [StageState.init]
    reqHasEscrow := by intro r hr; cases hr
    escrowOwned := by intro e he; cases he
    leaseOwned := by intro l hl; cases hl
  }

/-- **Admit Preserves `SystemGood` (PROVED):** Both successful admissions and
rejected admissions (which roll back cleanly) preserve `SystemGood`. -/
theorem admit_preserves_good {σ : SystemState} {reqId numTokens : Nat}
    {matchedLIDs : List Nat} {stageCaps : List (Nat → Nat)}
    (hg : SystemGood σ) :
    SystemGood (σ.admit reqId numTokens matchedLIDs stageCaps).1 := by
  unfold SystemState.admit
  split
  · exact hg
  · rename_i hcond
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, not_or] at hcond
    have hfresh : reqId ∉ σ.reqs.map (·.id) := hcond.2
    dsimp only
    cases hm : σ.stages.mapM (fun st => admitStage st reqId _ _) with
    | none => exact hg
    | some stages' =>
      rcases mapM_option_spec hm with ⟨hlen, hget⟩
      refine {
        blockSizePos := hg.blockSizePos
        reqIdsNodup := List.nodup_cons.mpr ⟨hfresh, hg.reqIdsNodup⟩
        stagesGood := fun i hi => ?_
      }
      have hi0 : i < σ.stages.length := hlen ▸ hi
      exact admitStage_preserves_stageGood (hg.stagesGood i hi0) hfresh (hget i hi0)

/-! ### Filter lemmas for `materializeStage`, `cancel`, `finish` -/

theorem sumFreeEscrow_filter_ne {reqId : Nat} {es : List EscrowEntry} {e : EscrowEntry}
    (hnodup : (es.map (·.reqId)).Nodup) (he : e ∈ es) (hrid : e.reqId = reqId) :
    sumFreeEscrow (es.filter (·.reqId != reqId)) + e.freeCount = sumFreeEscrow es := by
  induction es with
  | nil => cases he
  | cons x rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [List.filter_cons, sumFreeEscrow]
    by_cases hxeq : x.reqId = reqId
    · have hfb : (x.reqId != reqId) = false := by simp [hxeq]
      simp only [hfb, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp he with rfl | hmemrest
      · have hfilt : rest.filter (·.reqId != reqId) = rest := by
          apply List.filter_eq_self.mpr
          intro y hy
          simp only [bne_iff_ne]
          intro hyx
          exact hnot (hxeq ▸ hyx ▸ List.mem_map_of_mem hy)
        rw [hfilt]; omega
      · exact absurd (hxeq ▸ hrid ▸ List.mem_map_of_mem hmemrest) hnot
    · have htb : (x.reqId != reqId) = true := bne_iff_ne.mpr hxeq
      simp only [htb, ↓reduceIte, sumFreeEscrow]
      rcases List.mem_cons.mp he with rfl | hmemrest
      · exact absurd hrid hxeq
      · have := ih hrest hmemrest
        omega

theorem sumEscrowTotal_filter_ne {reqId : Nat} {es : List EscrowEntry} {e : EscrowEntry}
    (hnodup : (es.map (·.reqId)).Nodup) (he : e ∈ es) (hrid : e.reqId = reqId) :
    sumEscrowTotal (es.filter (·.reqId != reqId)) + (e.freeCount + e.victims.length) =
      sumEscrowTotal es := by
  induction es with
  | nil => cases he
  | cons x rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [List.filter_cons, sumEscrowTotal]
    by_cases hxeq : x.reqId = reqId
    · have hfb : (x.reqId != reqId) = false := by simp [hxeq]
      simp only [hfb, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp he with rfl | hmemrest
      · have hfilt : rest.filter (·.reqId != reqId) = rest := by
          apply List.filter_eq_self.mpr
          intro y hy
          simp only [bne_iff_ne]
          intro hyx
          exact hnot (hxeq ▸ hyx ▸ List.mem_map_of_mem hy)
        rw [hfilt]; omega
      · exact absurd (hxeq ▸ hrid ▸ List.mem_map_of_mem hmemrest) hnot
    · have htb : (x.reqId != reqId) = true := bne_iff_ne.mpr hxeq
      simp only [htb, ↓reduceIte, sumEscrowTotal]
      rcases List.mem_cons.mp he with rfl | hmemrest
      · exact absurd hrid hxeq
      · have := ih hrest hmemrest
        omega

theorem sumFreeEscrow_filter_le (p : EscrowEntry → Bool) (es : List EscrowEntry) :
    sumFreeEscrow (es.filter p) ≤ sumFreeEscrow es := by
  induction es with
  | nil => exact Nat.le_refl 0
  | cons x rest ih =>
    simp only [List.filter_cons, sumFreeEscrow]
    split
    · simp only [sumFreeEscrow]; omega
    · omega

theorem allVictims_filter_sublist (p : EscrowEntry → Bool) (es : List EscrowEntry) :
    (allVictims (es.filter p)).Sublist (allVictims es) := by
  induction es with
  | nil => exact List.Sublist.slnil
  | cons x rest ih =>
    simp only [List.filter_cons, allVictims]
    split
    · simp only [allVictims]
      exact List.Sublist.append (List.Sublist.refl x.victims) ih
    · exact List.Sublist.trans ih (List.sublist_append_right x.victims (allVictims rest))

theorem allLeased_filter_subset {p : LeaseEntry → Bool} {ls : List LeaseEntry} {b : Nat}
    (hb : b ∈ allLeased (ls.filter p)) : b ∈ allLeased ls := by
  rcases mem_allLeased_iff.mp hb with ⟨l, hl, hbl⟩
  exact mem_allLeased_iff.mpr ⟨l, (List.mem_filter.mp hl).1, hbl⟩

theorem allSeqShared_filter_subset {p : SeqEntry → Bool} {qs : List SeqEntry} {b : Nat}
    (hb : b ∈ allSeqShared (qs.filter p)) : b ∈ allSeqShared qs := by
  rcases mem_allSeqShared_iff.mp hb with ⟨q, hq, hbq⟩
  exact mem_allSeqShared_iff.mpr ⟨q, (List.mem_filter.mp hq).1, hbq⟩

theorem allVictims_disjoint_other {reqId : Nat} {es : List EscrowEntry} {e : EscrowEntry}
    (hnodup : (allVictims es).Nodup) (he : e ∈ es) (hrid : e.reqId = reqId)
    {v : Nat} (hv_other : v ∈ allVictims (es.filter (·.reqId != reqId))) :
    v ∉ e.victims := by
  induction es with
  | nil => cases he
  | cons x rest ih =>
    simp only [allVictims, List.nodup_append] at hnodup
    rcases hnodup with ⟨hxn, hrn, hdisj⟩
    simp only [List.filter_cons] at hv_other
    rcases List.mem_cons.mp he with rfl | hrest
    · have hfb : (e.reqId != reqId) = false := by simp [hrid]
      rw [hfb] at hv_other
      simp only [Bool.false_eq_true, ↓reduceIte] at hv_other
      have hv_rest : v ∈ allVictims rest := (allVictims_filter_sublist _ rest).subset hv_other
      intro hve
      exact hdisj v hve v hv_rest rfl
    · split at hv_other
      · simp only [allVictims, List.mem_append] at hv_other
        rcases hv_other with hvx | hvfilt
        · intro hve
          exact hdisj v hvx v (mem_allVictims_iff.mpr ⟨e, hrest, hve⟩) rfl
        · exact ih hrn hrest hvfilt
      · exact ih hrn hrest hv_other

theorem map_markMat_ids (reqId stageIdx : Nat) (reqs : List Req) :
    (reqs.map fun q => if q.id == reqId then { q with matStages := stageIdx :: q.matStages } else q).map (·.id) =
      reqs.map (·.id) := by
  induction reqs with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.map_cons]
    rw [ih]
    by_cases h : q.id = reqId
    · simp [h]
    · simp [beq_false_of_ne h]

theorem map_markMat_eq_self {reqId stageIdx : Nat} {reqs : List Req}
    (hnot : reqId ∉ reqs.map (·.id)) :
    (reqs.map fun x => if x.id == reqId then { x with matStages := stageIdx :: x.matStages } else x) = reqs := by
  induction reqs with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hnot
    have hfb : (q.id == reqId) = false := beq_false_of_ne (Ne.symm hnot.1)
    simp only [List.map_cons, hfb, Bool.false_eq_true, ↓reduceIte, ih hnot.2]

theorem sumAdmittedSuffix_markMat_eq {B reqId stageIdx : Nat} {reqs : List Req} {r : Req}
    (hnodup : (reqs.map (·.id)).Nodup) (hr : r ∈ reqs) (hrid : r.id = reqId)
    (hnotmat : stageIdx ∉ r.matStages) :
    sumAdmittedSuffix B (reqs.map fun q =>
      if q.id == reqId then { q with matStages := stageIdx :: q.matStages } else q) stageIdx +
      suffixBlocks r.numTokens r.endpoint B =
      sumAdmittedSuffix B reqs stageIdx := by
  induction reqs with
  | nil => cases hr
  | cons q rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [List.map_cons, sumAdmittedSuffix]
    by_cases hqeq : q.id = reqId
    · have htb : (q.id == reqId) = true := beq_iff_eq.mpr hqeq
      simp only [htb, ↓reduceIte, List.mem_cons, true_or]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · rw [map_markMat_eq_self (hqeq ▸ hnot)]
        simp only [hnotmat, ↓reduceIte]
        omega
      · exact absurd (hqeq ▸ hrid ▸ List.mem_map_of_mem hrrest) hnot
    · have hfb : (q.id == reqId) = false := beq_false_of_ne hqeq
      simp only [hfb, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · exact absurd hrid hqeq
      · have := ih hrest hrrest
        omega

theorem sumAdmittedSuffix_markMat_ne {B reqId stageIdx i : Nat} (reqs : List Req)
    (hne : i ≠ stageIdx) :
    sumAdmittedSuffix B (reqs.map fun q =>
      if q.id == reqId then { q with matStages := stageIdx :: q.matStages } else q) i =
      sumAdmittedSuffix B reqs i := by
  induction reqs with
  | nil => rfl
  | cons q rest ih =>
    simp only [List.map_cons, sumAdmittedSuffix]
    split
    · simp only [List.mem_cons, hne, false_or, ih]
    · simp only [ih]

theorem freeCount_le_sumFreeEscrow {es : List EscrowEntry} {e : EscrowEntry} (he : e ∈ es) :
    e.freeCount ≤ sumFreeEscrow es := by
  induction es with
  | nil => cases he
  | cons x rest ih =>
    simp only [sumFreeEscrow]
    rcases List.mem_cons.mp he with rfl | hrest
    · omega
    · have := ih hrest; omega

/-- **Materialization Never OOMs (PROVED):** For any admitted request `r` that
has not yet materialized on stage `s`, `StageGood` guarantees `r`'s suffix need
`e.freeCount + e.victims.length` fits within `st.freeBlocks + e.victims.length`. -/
theorem materialize_never_oom {B s : Nat} {reqs : List Req} {st : StageState}
    {e : EscrowEntry}
    (hg : StageGood B reqs s st) (he : e ∈ st.escrows) :
    e.freeCount + e.victims.length ≤ st.freeBlocks + e.victims.length := by
  have hle := freeCount_le_sumFreeEscrow he
  have hfr := hg.freeHeadroom
  omega

/-- **MaterializeStage Preserves `SystemGood` (PROVED):** Evicting only `reqId`'s
victims on `stageIdx`, allocating `need` blocks, and releasing ONLY `stageIdx`'s
lease preserves `SystemGood` across all stages. -/
theorem materialize_preserves_good {σ : SystemState} {reqId stageIdx : Nat}
    (hg : SystemGood σ) :
    SystemGood (σ.materializeStage reqId stageIdx).1 := by
  unfold SystemState.materializeStage
  cases hr : σ.reqs.find? (·.id == reqId) with
  | none => exact hg
  | some r =>
    cases hst : σ.stages[stageIdx]? with
    | none => exact hg
    | some st =>
      dsimp only
      split
      · exact hg
      · rename_i hnotmat_d
        have hnotmat : stageIdx ∉ r.matStages := of_decide_eq_false (Bool.eq_false_iff.mpr hnotmat_d)
        cases he : st.escrows.find? (·.reqId == reqId) with
        | none => exact hg
        | some e =>
          dsimp only
          split
          · exact hg
          · rename_i hfit
            have hrMem : r ∈ σ.reqs := List.mem_of_find?_eq_some hr
            have hrPred := List.find?_some hr
            have hrid : r.id = reqId := beq_iff_eq.mp hrPred
            have hstLt : stageIdx < σ.stages.length := by
              cases hlt : decide (stageIdx < σ.stages.length)
              · have := List.getElem?_eq_none (Nat.le_of_not_lt (of_decide_eq_false hlt))
                rw [this] at hst; cases hst
              · exact of_decide_eq_true hlt
            have hstEq : σ.stages[stageIdx] = st := Option.some.inj (by rw [← List.getElem?_eq_getElem hstLt]; exact hst)
            have hsg : StageGood σ.blockSize σ.reqs stageIdx st := hstEq ▸ hg.stagesGood stageIdx hstLt
            have heMem : e ∈ st.escrows := List.mem_of_find?_eq_some he
            have hePred := List.find?_some he
            have herid : e.reqId = reqId := beq_iff_eq.mp hePred
            refine {
              blockSizePos := hg.blockSizePos
              reqIdsNodup := (map_markMat_ids reqId stageIdx σ.reqs) ▸ hg.reqIdsNodup
              stagesGood := fun i hi => ?_
            }
            have hi' : i < σ.stages.length := by simpa [updateAt_length] using hi
            by_cases his : i = stageIdx
            · subst his
              dsimp only
              rw [updateAt_getElem_eq i _ σ.stages hi']
              have hsf_filt := sumFreeEscrow_filter_ne hsg.escrowIdsNodup heMem herid
              have htot_filt := sumEscrowTotal_filter_ne hsg.escrowIdsNodup heMem herid
              have hcnt_r : e.freeCount + e.victims.length = suffixBlocks r.numTokens r.endpoint σ.blockSize := by
                rcases hsg.reqHasEscrow r hrMem hnotmat with ⟨e', he', hrid', hcnt'⟩
                have huniq : e = e' := eq_of_mem_nodup_map hsg.escrowIdsNodup heMem he' (herid.trans (hrid.symm.trans hrid'.symm))
                rw [huniq]; exact hcnt'
              have hsuf_eq := sumAdmittedSuffix_markMat_eq (B := σ.blockSize) hg.reqIdsNodup hrMem hrid hnotmat
              refine {
                freeHeadroom := by
                  dsimp only
                  have hfr := hsg.freeHeadroom
                  omega
                victimsNodup := (allVictims_filter_sublist _ st.escrows).nodup hsg.victimsNodup
                victimsValid := by
                  intro v hv
                  dsimp only at hv ⊢
                  have hv0 : v ∈ allVictims st.escrows := (allVictims_filter_sublist _ st.escrows).subset hv
                  have hval0 := hsg.victimsValid v hv0
                  have hvnot_e : v ∉ e.victims := allVictims_disjoint_other hsg.victimsNodup heMem herid hv
                  refine ⟨List.mem_filter.mpr ⟨hval0.1, by simp [hvnot_e]⟩,
                    fun hl => hval0.2.1 (allLeased_filter_subset hl), ?_⟩
                  simp only [allSeqShared, List.mem_append]
                  rintro (hsh | hq0)
                  · cases hlf : st.leases.find? (·.reqId == reqId) with
                    | none => rw [hlf] at hsh; cases hsh
                    | some l =>
                      rw [hlf] at hsh
                      exact hval0.2.1 (mem_allLeased_iff.mpr ⟨l, List.mem_of_find?_eq_some hlf, hsh⟩)
                  · exact hval0.2.2 hq0
                leasedCached := by
                  intro b hb
                  dsimp only at hb ⊢
                  have hb0 := allLeased_filter_subset hb
                  have hbc := hsg.leasedCached b hb0
                  have hbnot : b ∉ e.victims := by
                    intro hbe
                    exact (hsg.victimsValid b (mem_allVictims_iff.mpr ⟨e, heMem, hbe⟩)).2.1 hb0
                  exact List.mem_filter.mpr ⟨hbc, by simp [hbnot]⟩
                escrowSumEq := by
                  dsimp only
                  have hsum0 := hsg.escrowSumEq
                  omega
                escrowIdsNodup := by
                  have hsub : (st.escrows.filter (·.reqId != reqId)).map (·.reqId) |>.Sublist (st.escrows.map (·.reqId)) :=
                    (List.filter_sublist).map _
                  exact hsub.nodup hsg.escrowIdsNodup
                reqHasEscrow := by
                  intro q hq hnm
                  rcases List.mem_map.mp hq with ⟨q0, hq0, rfl⟩
                  by_cases hqeq : q0.id = reqId
                  · simp [beq_iff_eq.mpr hqeq] at hnm
                  · have hfb : (q0.id == reqId) = false := beq_false_of_ne hqeq
                    simp only [hfb, Bool.false_eq_true, ↓reduceIte] at hnm ⊢
                    rcases hsg.reqHasEscrow q0 hq0 hnm with ⟨ex, hex, hrex, hcntx⟩
                    refine ⟨ex, List.mem_filter.mpr ⟨hex, bne_iff_ne.mpr (hrex ▸ hqeq)⟩, hrex, hcntx⟩
                escrowOwned := by
                  intro ex hex
                  dsimp only at hex
                  rcases List.mem_filter.mp hex with ⟨hex0, hne⟩
                  have hne' : ex.reqId ≠ reqId := bne_iff_ne.mp hne
                  rcases hsg.escrowOwned ex hex0 with ⟨q0, hq0, hreq0, hnm0⟩
                  have hfb : (q0.id == reqId) = false := beq_false_of_ne (hreq0 ▸ hne')
                  refine ⟨q0, List.mem_map.mpr ⟨q0, hq0, by simp [hfb]⟩, hreq0, hnm0⟩
                leaseOwned := by
                  intro lx hlx
                  dsimp only at hlx
                  rcases List.mem_filter.mp hlx with ⟨hlx0, hne⟩
                  have hne' : lx.reqId ≠ reqId := bne_iff_ne.mp hne
                  rcases hsg.leaseOwned lx hlx0 with ⟨q0, hq0, hreq0, hnm0⟩
                  have hfb : (q0.id == reqId) = false := beq_false_of_ne (hreq0 ▸ hne')
                  refine ⟨q0, List.mem_map.mpr ⟨q0, hq0, by simp [hfb]⟩, hreq0, hnm0⟩
              }
            · dsimp only
              rw [updateAt_getElem_ne stageIdx i _ σ.stages hi' his]
              have hsgi := hg.stagesGood i hi'
              refine {
                freeHeadroom := hsgi.freeHeadroom
                victimsNodup := hsgi.victimsNodup
                victimsValid := hsgi.victimsValid
                leasedCached := hsgi.leasedCached
                escrowSumEq := by rw [sumAdmittedSuffix_markMat_ne σ.reqs his]; exact hsgi.escrowSumEq
                escrowIdsNodup := hsgi.escrowIdsNodup
                reqHasEscrow := by
                  intro q hq hnm
                  rcases List.mem_map.mp hq with ⟨q0, hq0, rfl⟩
                  by_cases hqeq : q0.id = reqId
                  · have htb : (q0.id == reqId) = true := beq_iff_eq.mpr hqeq
                    simp only [htb, ↓reduceIte, List.mem_cons, his, false_or] at hnm ⊢
                    exact hsgi.reqHasEscrow q0 hq0 hnm
                  · have hfb : (q0.id == reqId) = false := beq_false_of_ne hqeq
                    simp only [hfb, Bool.false_eq_true, ↓reduceIte] at hnm ⊢
                    exact hsgi.reqHasEscrow q0 hq0 hnm
                escrowOwned := by
                  intro ex hex
                  rcases hsgi.escrowOwned ex hex with ⟨q0, hq0, hreq0, hnm0⟩
                  by_cases hqeq : q0.id = reqId
                  · have htb : (q0.id == reqId) = true := beq_iff_eq.mpr hqeq
                    refine ⟨{ q0 with matStages := stageIdx :: q0.matStages },
                      List.mem_map.mpr ⟨q0, hq0, by simp [htb]⟩, hreq0, by simp [his, hnm0]⟩
                  · have hfb : (q0.id == reqId) = false := beq_false_of_ne hqeq
                    exact ⟨q0, List.mem_map.mpr ⟨q0, hq0, by simp [hfb]⟩, hreq0, hnm0⟩
                leaseOwned := by
                  intro lx hlx
                  rcases hsgi.leaseOwned lx hlx with ⟨q0, hq0, hreq0, hnm0⟩
                  by_cases hqeq : q0.id = reqId
                  · have htb : (q0.id == reqId) = true := beq_iff_eq.mpr hqeq
                    refine ⟨{ q0 with matStages := stageIdx :: q0.matStages },
                      List.mem_map.mpr ⟨q0, hq0, by simp [htb]⟩, hreq0, by simp [his, hnm0]⟩
                  · have hfb : (q0.id == reqId) = false := beq_false_of_ne hqeq
                    exact ⟨q0, List.mem_map.mpr ⟨q0, hq0, by simp [hfb]⟩, hreq0, hnm0⟩
              }

theorem sumAdmittedSuffix_filter_ne_of_not_mat {B reqId s : Nat} {reqs : List Req} {r : Req}
    (hnodup : (reqs.map (·.id)).Nodup) (hr : r ∈ reqs) (hrid : r.id = reqId)
    (hnotmat : s ∉ r.matStages) :
    sumAdmittedSuffix B (reqs.filter (·.id != reqId)) s + suffixBlocks r.numTokens r.endpoint B =
      sumAdmittedSuffix B reqs s := by
  induction reqs with
  | nil => cases hr
  | cons q rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [List.filter_cons, sumAdmittedSuffix]
    by_cases hqeq : q.id = reqId
    · have hfb : (q.id != reqId) = false := by simp [hqeq]
      simp only [hfb, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · have hfilt : rest.filter (·.id != reqId) = rest := by
          apply List.filter_eq_self.mpr
          intro x hx
          exact bne_iff_ne.mpr fun hxid => hnot (hqeq ▸ hxid ▸ List.mem_map_of_mem hx)
        rw [hfilt]
        simp only [hnotmat, ↓reduceIte]
        omega
      · exact absurd (hqeq ▸ hrid ▸ List.mem_map_of_mem hrrest) hnot
    · have htb : (q.id != reqId) = true := bne_iff_ne.mpr hqeq
      simp only [htb, ↓reduceIte, sumAdmittedSuffix]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · exact absurd hrid hqeq
      · have := ih hrest hrrest
        omega

theorem sumAdmittedSuffix_filter_ne_of_mat {B reqId s : Nat} {reqs : List Req} {r : Req}
    (hnodup : (reqs.map (·.id)).Nodup) (hr : r ∈ reqs) (hrid : r.id = reqId)
    (hmat : s ∈ r.matStages) :
    sumAdmittedSuffix B (reqs.filter (·.id != reqId)) s = sumAdmittedSuffix B reqs s := by
  induction reqs with
  | nil => cases hr
  | cons q rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hnot, hrest⟩
    simp only [List.filter_cons, sumAdmittedSuffix]
    by_cases hqeq : q.id = reqId
    · have hfb : (q.id != reqId) = false := by simp [hqeq]
      simp only [hfb, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · have hfilt : rest.filter (·.id != reqId) = rest := by
          apply List.filter_eq_self.mpr
          intro x hx
          exact bne_iff_ne.mpr fun hxid => hnot (hqeq ▸ hxid ▸ List.mem_map_of_mem hx)
        rw [hfilt]
        simp only [hmat, ↓reduceIte]
        omega
      · exact absurd (hqeq ▸ hrid ▸ List.mem_map_of_mem hrrest) hnot
    · have htb : (q.id != reqId) = true := bne_iff_ne.mpr hqeq
      simp only [htb, ↓reduceIte, sumAdmittedSuffix]
      rcases List.mem_cons.mp hr with rfl | hrrest
      · exact absurd hrid hqeq
      · rw [ih hrest hrrest]

/-- **Cancel Preserves `SystemGood` (PROVED):** Releasing escrow first then lease
on unmaterialized stages and freeing sequences on materialized stages preserves
`SystemGood` across all stages. -/
theorem cancel_preserves_good {σ : SystemState} {reqId : Nat}
    (hg : SystemGood σ) :
    SystemGood (σ.cancel reqId).1 := by
  unfold SystemState.cancel
  cases hr : σ.reqs.find? (·.id == reqId) with
  | none => exact hg
  | some r =>
    dsimp only
    have hrMem : r ∈ σ.reqs := List.mem_of_find?_eq_some hr
    have hrPred := List.find?_some hr
    have hrid : r.id = reqId := beq_iff_eq.mp hrPred
    refine {
      blockSizePos := hg.blockSizePos
      reqIdsNodup := (List.filter_sublist.map _).nodup hg.reqIdsNodup
      stagesGood := fun i hi => ?_
    }
    simp only [List.length_map, List.length_range] at hi
    simp only [List.getElem_map, List.getElem_range, List.getElem?_eq_getElem hi]
    have hsg := hg.stagesGood i hi
    by_cases hmat : i ∈ r.matStages
    · simp only [decide_eq_true hmat, ↓reduceIte]
      have hnotOwn : ∀ q ∈ σ.reqs, i ∉ q.matStages → q.id ≠ reqId := by
        intro q hq hnm hEq
        have hqr : q = r := eq_of_mem_nodup_map hg.reqIdsNodup hq hrMem (hEq.trans hrid.symm)
        exact hnm (hqr ▸ hmat)
      refine {
        freeHeadroom := by dsimp only; have := hsg.freeHeadroom; omega
        victimsNodup := hsg.victimsNodup
        victimsValid := fun v hv => by
          have hv0 := hsg.victimsValid v hv
          exact ⟨hv0.1, hv0.2.1, fun hq => hv0.2.2 (allSeqShared_filter_subset hq)⟩
        leasedCached := hsg.leasedCached
        escrowSumEq := by
          rw [sumAdmittedSuffix_filter_ne_of_mat hg.reqIdsNodup hrMem hrid hmat]
          exact hsg.escrowSumEq
        escrowIdsNodup := hsg.escrowIdsNodup
        reqHasEscrow := fun q hq hnm => hsg.reqHasEscrow q (List.mem_filter.mp hq).1 hnm
        escrowOwned := fun e he => by
          rcases hsg.escrowOwned e he with ⟨q, hq, hqid, hnm⟩
          exact ⟨q, List.mem_filter.mpr ⟨hq, bne_iff_ne.mpr (hnotOwn q hq hnm)⟩, hqid, hnm⟩
        leaseOwned := fun l hl => by
          rcases hsg.leaseOwned l hl with ⟨q, hq, hqid, hnm⟩
          exact ⟨q, List.mem_filter.mpr ⟨hq, bne_iff_ne.mpr (hnotOwn q hq hnm)⟩, hqid, hnm⟩
      }
    · simp only [decide_eq_false hmat, Bool.false_eq_true, ↓reduceIte]
      rcases hsg.reqHasEscrow r hrMem hmat with ⟨e, he, herid, hcnt⟩
      have herid' : e.reqId = reqId := herid.trans hrid
      have htot := sumEscrowTotal_filter_ne hsg.escrowIdsNodup he herid'
      have hsuf := sumAdmittedSuffix_filter_ne_of_not_mat (B := σ.blockSize) hg.reqIdsNodup hrMem hrid hmat
      refine {
        freeHeadroom := Nat.le_trans (Nat.add_le_add_left (sumFreeEscrow_filter_le _ _) _) hsg.freeHeadroom
        victimsNodup := (allVictims_filter_sublist _ _).nodup hsg.victimsNodup
        victimsValid := fun v hv => by
          have hv0 := hsg.victimsValid v ((allVictims_filter_sublist _ _).subset hv)
          exact ⟨hv0.1, fun hl => hv0.2.1 (allLeased_filter_subset hl), hv0.2.2⟩
        leasedCached := fun b hb => hsg.leasedCached b (allLeased_filter_subset hb)
        escrowSumEq := by dsimp only; have hsum0 := hsg.escrowSumEq; omega
        escrowIdsNodup := (List.filter_sublist.map _).nodup hsg.escrowIdsNodup
        reqHasEscrow := fun q hq hnm => by
          rcases List.mem_filter.mp hq with ⟨hq0, hne⟩
          rcases hsg.reqHasEscrow q hq0 hnm with ⟨ex, hex, hrex, hcntx⟩
          exact ⟨ex, List.mem_filter.mpr ⟨hex, hrex ▸ hne⟩, hrex, hcntx⟩
        escrowOwned := fun ex hex => by
          rcases List.mem_filter.mp hex with ⟨hex0, hne⟩
          rcases hsg.escrowOwned ex hex0 with ⟨q, hq, hqid, hnm⟩
          exact ⟨q, List.mem_filter.mpr ⟨hq, hqid ▸ hne⟩, hqid, hnm⟩
        leaseOwned := fun lx hlx => by
          rcases List.mem_filter.mp hlx with ⟨hlx0, hne⟩
          rcases hsg.leaseOwned lx hlx0 with ⟨q, hq, hqid, hnm⟩
          exact ⟨q, List.mem_filter.mpr ⟨hq, hqid ▸ hne⟩, hqid, hnm⟩
      }

/-- **Finish Preserves `SystemGood` (PROVED):** Completing a fully materialized
request caches new blocks, frees remaining sequence blocks, and preserves
`SystemGood`. -/
theorem finish_preserves_good {σ : SystemState} {reqId : Nat} {newLIDs : List Nat}
    (hg : SystemGood σ) :
    SystemGood (σ.finish reqId newLIDs).1 := by
  unfold SystemState.finish
  cases hr : σ.reqs.find? (·.id == reqId) with
  | none => exact hg
  | some r =>
    dsimp only
    split
    · exact hg
    · rename_i hall_not
      have hall : ∀ i ∈ List.range σ.stages.length, i ∈ r.matStages := by
        by_cases h : ∀ i ∈ List.range σ.stages.length, i ∈ r.matStages
        · exact h
        · exfalso
          apply hall_not
          simp only [decide_eq_false h, Bool.not_false]
      have hrMem : r ∈ σ.reqs := List.mem_of_find?_eq_some hr
      have hrPred := List.find?_some hr
      have hrid : r.id = reqId := beq_iff_eq.mp hrPred
      refine {
        blockSizePos := hg.blockSizePos
        reqIdsNodup := (List.filter_sublist.map _).nodup hg.reqIdsNodup
        stagesGood := fun i hi => ?_
      }
      simp only [List.length_map] at hi
      simp only [List.getElem_map]
      have hmat : i ∈ r.matStages := hall i (List.mem_range.mpr hi)
      have hsg := hg.stagesGood i hi
      have hnotOwn : ∀ q ∈ σ.reqs, i ∉ q.matStages → q.id ≠ reqId := by
        intro q hq hnm hEq
        have hqr : q = r := eq_of_mem_nodup_map hg.reqIdsNodup hq hrMem (hEq.trans hrid.symm)
        exact hnm (hqr ▸ hmat)
      cases hq : σ.stages[i].seqs.find? (·.reqId == reqId) with
      | none =>
        exact {
          freeHeadroom := hsg.freeHeadroom
          victimsNodup := hsg.victimsNodup
          victimsValid := hsg.victimsValid
          leasedCached := hsg.leasedCached
          escrowSumEq := by rw [sumAdmittedSuffix_filter_ne_of_mat hg.reqIdsNodup hrMem hrid hmat]; exact hsg.escrowSumEq
          escrowIdsNodup := hsg.escrowIdsNodup
          reqHasEscrow := fun q hq0 hnm => hsg.reqHasEscrow q (List.mem_filter.mp hq0).1 hnm
          escrowOwned := fun e he => by
            rcases hsg.escrowOwned e he with ⟨q, hq0, hqid, hnm⟩
            exact ⟨q, List.mem_filter.mpr ⟨hq0, bne_iff_ne.mpr (hnotOwn q hq0 hnm)⟩, hqid, hnm⟩
          leaseOwned := fun l hl => by
            rcases hsg.leaseOwned l hl with ⟨q, hq0, hqid, hnm⟩
            exact ⟨q, List.mem_filter.mpr ⟨hq0, bne_iff_ne.mpr (hnotOwn q hq0 hnm)⟩, hqid, hnm⟩
        }
      | some seq =>
        exact {
          freeHeadroom := by dsimp only; have := hsg.freeHeadroom; omega
          victimsNodup := hsg.victimsNodup
          victimsValid := fun v hv => by
            have hv0 := hsg.victimsValid v hv
            exact ⟨List.mem_append_left _ hv0.1, hv0.2.1, fun hsq => hv0.2.2 (allSeqShared_filter_subset hsq)⟩
          leasedCached := fun b hb => List.mem_append_left _ (hsg.leasedCached b hb)
          escrowSumEq := by rw [sumAdmittedSuffix_filter_ne_of_mat hg.reqIdsNodup hrMem hrid hmat]; exact hsg.escrowSumEq
          escrowIdsNodup := hsg.escrowIdsNodup
          reqHasEscrow := fun q hq0 hnm => hsg.reqHasEscrow q (List.mem_filter.mp hq0).1 hnm
          escrowOwned := fun e he => by
            rcases hsg.escrowOwned e he with ⟨q, hq0, hqid, hnm⟩
            exact ⟨q, List.mem_filter.mpr ⟨hq0, bne_iff_ne.mpr (hnotOwn q hq0 hnm)⟩, hqid, hnm⟩
          leaseOwned := fun l hl => by
            rcases hsg.leaseOwned l hl with ⟨q, hq0, hqid, hnm⟩
            exact ⟨q, List.mem_filter.mpr ⟨hq0, bne_iff_ne.mpr (hnotOwn q hq0 hnm)⟩, hqid, hnm⟩
        }

/-- **EvictStage Preserves `SystemGood` (PROVED):** Local eviction only removes
unleased, un-escrowed cached blocks and frees 1 block. -/
theorem evictStage_preserves_good {σ : SystemState} {stageIdx lid : Nat}
    (hg : SystemGood σ) :
    SystemGood (σ.evictStage stageIdx lid).1 := by
  unfold SystemState.evictStage
  cases hst : σ.stages[stageIdx]? with
  | none => exact hg
  | some st =>
    dsimp only
    split
    · rename_i hcond
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not] at hcond
      rcases hcond with ⟨⟨⟨hcached, hnlease⟩, hnseq⟩, hnvic⟩
      have hstLt : stageIdx < σ.stages.length := by
        cases hlt : decide (stageIdx < σ.stages.length)
        · have := List.getElem?_eq_none (Nat.le_of_not_lt (of_decide_eq_false hlt))
          rw [this] at hst; cases hst
        · exact of_decide_eq_true hlt
      have hstEq : σ.stages[stageIdx] = st := Option.some.inj (by rw [← List.getElem?_eq_getElem hstLt]; exact hst)
      have hsg : StageGood σ.blockSize σ.reqs stageIdx st := hstEq ▸ hg.stagesGood stageIdx hstLt
      refine {
        blockSizePos := hg.blockSizePos
        reqIdsNodup := hg.reqIdsNodup
        stagesGood := fun i hi => ?_
      }
      have hi' : i < σ.stages.length := by simpa [updateAt_length] using hi
      by_cases his : i = stageIdx
      · subst his
        dsimp only
        rw [updateAt_getElem_eq i _ σ.stages hi']
        exact {
          freeHeadroom := by dsimp only; have := hsg.freeHeadroom; omega
          victimsNodup := hsg.victimsNodup
          victimsValid := fun v hv => by
            have hv0 := hsg.victimsValid v hv
            have hvne : v ≠ lid := fun heq => hnvic (heq ▸ hv)
            exact ⟨List.mem_filter.mpr ⟨hv0.1, bne_iff_ne.mpr hvne⟩, hv0.2.1, hv0.2.2⟩
          leasedCached := fun b hb => by
            have hbne : b ≠ lid := fun heq => hnlease (heq ▸ hb)
            exact List.mem_filter.mpr ⟨hsg.leasedCached b hb, bne_iff_ne.mpr hbne⟩
          escrowSumEq := hsg.escrowSumEq
          escrowIdsNodup := hsg.escrowIdsNodup
          reqHasEscrow := hsg.reqHasEscrow
          escrowOwned := hsg.escrowOwned
          leaseOwned := hsg.leaseOwned
        }
      · dsimp only
        rw [updateAt_getElem_ne stageIdx i _ σ.stages hi' his]
        exact hg.stagesGood i hi'
    · exact hg

/-! ### `convertVictimToFree` and `evictTree` lemmas -/

theorem convertVictimToFree_map_reqId (v : Nat) (es : List EscrowEntry) :
    (convertVictimToFree v es).map (·.reqId) = es.map (·.reqId) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [convertVictimToFree]
    split
    · simp
    · simp [ih]

theorem convertVictimToFree_spec {v : Nat} {es : List EscrowEntry}
    (hnodup : (allVictims es).Nodup) (hmem : v ∈ allVictims es) :
    sumFreeEscrow (convertVictimToFree v es) = sumFreeEscrow es + 1 ∧
    allVictims (convertVictimToFree v es) = (allVictims es).filter (· != v) ∧
    sumEscrowTotal (convertVictimToFree v es) = sumEscrowTotal es := by
  induction es with
  | nil => simp [allVictims] at hmem
  | cons e rest ih =>
    simp only [allVictims, List.nodup_append] at hnodup
    rcases hnodup with ⟨he, hrest, hdisj⟩
    simp only [convertVictimToFree, allVictims, List.filter_append]
    by_cases hve : v ∈ e.victims
    · simp only [hve, ↓reduceIte, sumFreeEscrow, allVictims, sumEscrowTotal]
      have hvnot_rest : v ∉ allVictims rest := fun h => hdisj v hve v h rfl
      have hflen := filter_ne_length_of_mem_nodup he hve
      refine ⟨by omega, by rw [filter_ne_eq_self_of_not_mem hvnot_rest], by omega⟩
    · simp only [hve, ↓reduceIte, sumFreeEscrow, allVictims, sumEscrowTotal]
      have hvrest : v ∈ allVictims rest := by
        simp only [allVictims, List.mem_append] at hmem
        rcases hmem with h1 | h2
        · exact absurd h1 hve
        · exact h2
      rcases ih hrest hvrest with ⟨ihf, iha, iht⟩
      refine ⟨by omega, by rw [filter_ne_eq_self_of_not_mem hve, iha], by omega⟩

theorem convertVictimToFree_mem_preserve {v : Nat} {es : List EscrowEntry}
    (hnodup : (allVictims es).Nodup) :
    (∀ e ∈ es, ∃ e' ∈ convertVictimToFree v es, e'.reqId = e.reqId ∧
      e'.freeCount + e'.victims.length = e.freeCount + e.victims.length) ∧
    (∀ e' ∈ convertVictimToFree v es, ∃ e ∈ es, e.reqId = e'.reqId) := by
  induction es with
  | nil => simp [convertVictimToFree]
  | cons x rest ih =>
    simp only [allVictims, List.nodup_append] at hnodup
    rcases hnodup with ⟨hx, hrest, _⟩
    rcases ih hrest with ⟨ih1, ih2⟩
    simp only [convertVictimToFree]
    by_cases hvx : v ∈ x.victims
    · simp only [hvx, ↓reduceIte]
      have hflen := filter_ne_length_of_mem_nodup hx hvx
      refine ⟨?_, ?_⟩
      · intro e he
        rcases List.mem_cons.mp he with rfl | her
        · exact ⟨{ e with freeCount := e.freeCount + 1, victims := e.victims.filter (· != v) },
            List.mem_cons_self, rfl, by dsimp only; omega⟩
        · exact ⟨e, List.mem_cons_of_mem _ her, rfl, rfl⟩
      · intro e' he'
        rcases List.mem_cons.mp he' with rfl | her
        · exact ⟨x, List.mem_cons_self, rfl⟩
        · exact ⟨e', List.mem_cons_of_mem x her, rfl⟩
    · simp only [hvx, ↓reduceIte]
      refine ⟨?_, ?_⟩
      · intro e he
        rcases List.mem_cons.mp he with rfl | her
        · exact ⟨e, List.mem_cons_self, rfl, rfl⟩
        · rcases ih1 e her with ⟨e', he', hrid, hcnt⟩
          exact ⟨e', List.mem_cons_of_mem x he', hrid, hcnt⟩
      · intro e' he'
        rcases List.mem_cons.mp he' with rfl | her
        · exact ⟨e', List.mem_cons_self, rfl⟩
        · rcases ih2 e' her with ⟨e, he, hrid⟩
          exact ⟨e, List.mem_cons_of_mem x he, hrid⟩

/-- **EvictTree Preserves `SystemGood` (PROVED):** Evicting an unleased block
from the shared index releases it on every stage where resident and atomically
converts any escrowed victim entry into `+1` free-escrow unit. -/
theorem evictTree_preserves_good {σ : SystemState} {lid : Nat}
    (hg : SystemGood σ) :
    SystemGood (σ.evictTree lid).1 := by
  unfold SystemState.evictTree
  split
  · rename_i hunl_d
    have hunl : ∀ st ∈ σ.stages, lid ∉ allLeased st.leases := of_decide_eq_true hunl_d
    refine {
      blockSizePos := hg.blockSizePos
      reqIdsNodup := hg.reqIdsNodup
      stagesGood := fun i hi => ?_
    }
    simp only [List.length_map] at hi
    simp only [List.getElem_map]
    have hsg := hg.stagesGood i hi
    have hnlease : lid ∉ allLeased σ.stages[i].leases := hunl σ.stages[i] (List.getElem_mem hi)
    by_cases hc : lid ∈ σ.stages[i].cached
    · simp only [decide_eq_true hc, ↓reduceIte]
      by_cases hvic : lid ∈ allVictims σ.stages[i].escrows
      · simp only [decide_eq_true hvic, ↓reduceIte]
        have hnseq : lid ∉ allSeqShared σ.stages[i].seqs := (hsg.victimsValid lid hvic).2.2
        simp only [decide_eq_false hnseq, Bool.false_eq_true, ↓reduceIte]
        rcases convertVictimToFree_spec hsg.victimsNodup hvic with ⟨hcf, hca, hct⟩
        rcases convertVictimToFree_mem_preserve (v := lid) hsg.victimsNodup with ⟨hmp1, hmp2⟩
        exact {
          freeHeadroom := by dsimp only; rw [hcf]; have := hsg.freeHeadroom; omega
          victimsNodup := hca ▸ hsg.victimsNodup.filter _
          victimsValid := fun v hv => by
            dsimp only at hv ⊢
            rw [hca, List.mem_filter] at hv
            have hv0 := hsg.victimsValid v hv.1
            exact ⟨List.mem_filter.mpr ⟨hv0.1, hv.2⟩, hv0.2.1, hv0.2.2⟩
          leasedCached := fun b hb => by
            dsimp only at hb ⊢
            have hbne : b ≠ lid := fun heq => hnlease (heq ▸ hb)
            exact List.mem_filter.mpr ⟨hsg.leasedCached b hb, bne_iff_ne.mpr hbne⟩
          escrowSumEq := hct.trans hsg.escrowSumEq
          escrowIdsNodup := by dsimp only; rw [convertVictimToFree_map_reqId]; exact hsg.escrowIdsNodup
          reqHasEscrow := fun r hr hnm => by
            rcases hsg.reqHasEscrow r hr hnm with ⟨e, he, hrid, hcnt⟩
            rcases hmp1 e he with ⟨e', he', hrid', hcnt'⟩
            exact ⟨e', he', hrid'.trans hrid, hcnt'.trans hcnt⟩
          escrowOwned := fun e' he' => by
            dsimp only at he'
            rcases hmp2 e' he' with ⟨e, he, hrid⟩
            rcases hsg.escrowOwned e he with ⟨r, hr, hreq, hnm⟩
            exact ⟨r, hr, hreq.trans hrid, hnm⟩
          leaseOwned := hsg.leaseOwned
        }
      · simp only [decide_eq_false hvic, Bool.false_eq_true, ↓reduceIte]
        exact {
          freeHeadroom := by dsimp only; have := hsg.freeHeadroom; omega
          victimsNodup := hsg.victimsNodup
          victimsValid := fun v hv => by
            dsimp only at hv ⊢
            have hv0 := hsg.victimsValid v hv
            have hvne : v ≠ lid := fun heq => hvic (heq ▸ hv)
            exact ⟨List.mem_filter.mpr ⟨hv0.1, bne_iff_ne.mpr hvne⟩, hv0.2.1, hv0.2.2⟩
          leasedCached := fun b hb => by
            dsimp only at hb ⊢
            have hbne : b ≠ lid := fun heq => hnlease (heq ▸ hb)
            exact List.mem_filter.mpr ⟨hsg.leasedCached b hb, bne_iff_ne.mpr hbne⟩
          escrowSumEq := hsg.escrowSumEq
          escrowIdsNodup := hsg.escrowIdsNodup
          reqHasEscrow := hsg.reqHasEscrow
          escrowOwned := hsg.escrowOwned
          leaseOwned := hsg.leaseOwned
        }
    · simp only [decide_eq_false hc, Bool.false_eq_true, ↓reduceIte]
      exact hsg
  · exact hg

/-- Every single event preserves `SystemGood`. -/
theorem stepEvent_preserves_good {σ : SystemState} (hg : SystemGood σ) (ev : Event) :
    SystemGood (stepEvent σ ev) := by
  cases ev with
  | admit id toks lids => exact admit_preserves_good hg
  | materialize id s => exact materialize_preserves_good hg
  | cancel id => exact cancel_preserves_good hg
  | finish id newLIDs => exact finish_preserves_good hg
  | evictStage s lid => exact evictStage_preserves_good hg
  | evictTree lid => exact evictTree_preserves_good hg

/-- **Main Reachability Theorem (PROVED):** Every trace of WavePP events from a
valid initial configuration satisfies `SystemGood`. -/
theorem good_run (B : Nat) (hB : B > 0) (caps : List (Nat × Nat))
    (hcaps : ∀ c ∈ caps, c.2 ≤ c.1) (evs : List Event) :
    SystemGood (runEvents (SystemState.init B caps) evs) := by
  suffices h : ∀ (σ : SystemState), SystemGood σ → SystemGood (runEvents σ evs) from
    h _ (good_init B hB caps hcaps)
  induction evs with
  | nil => intro σ hg; exact hg
  | cons ev rest ih =>
    intro σ hg
    exact ih (stepEvent σ ev) (stepEvent_preserves_good hg ev)

/-- **Main Escrow-Covers-Admitted Reachability Corollary (PROVED):** In every
reachable state and on every stage `s`, `floor + Σ N_suf(r, e_r) ≤ freeBlocks + |victims|`. -/
theorem escrow_covers_admitted_run (B : Nat) (hB : B > 0) (caps : List (Nat × Nat))
    (hcaps : ∀ c ∈ caps, c.2 ≤ c.1) (evs : List Event) :
    let σ := runEvents (SystemState.init B caps) evs
    ∀ i (h : i < σ.stages.length),
      σ.stages[i].floor + sumAdmittedSuffix σ.blockSize σ.reqs i ≤
        σ.stages[i].freeBlocks + (allVictims σ.stages[i].escrows).length := by
  dsimp only
  intro i hi
  exact stageGood_escrow_covers_admitted ((good_run B hB caps hcaps evs).stagesGood i hi)

/-- **Zero Leaked Pins/Escrows at Drain (PROVED):** When all requests have
completed or cancelled (`σ.reqs = []`), every stage has empty `escrows` and
empty `leases`. -/
theorem drained_no_leaked_pins {σ : SystemState} (hg : SystemGood σ) (hempty : σ.reqs = []) :
    ∀ i (h : i < σ.stages.length),
      σ.stages[i].escrows = [] ∧ σ.stages[i].leases = [] := by
  intro i hi
  have hsg := hg.stagesGood i hi
  refine ⟨?_, ?_⟩
  · cases he : σ.stages[i].escrows with
    | nil => rfl
    | cons e rest =>
      rcases hsg.escrowOwned e (he ▸ List.mem_cons_self) with ⟨r, hr, _⟩
      rw [hempty] at hr; cases hr
  · cases hl : σ.stages[i].leases with
    | nil => rfl
    | cons l rest =>
      rcases hsg.leaseOwned l (hl ▸ List.mem_cons_self) with ⟨r, hr, _⟩
      rw [hempty] at hr; cases hr

end WavePP
