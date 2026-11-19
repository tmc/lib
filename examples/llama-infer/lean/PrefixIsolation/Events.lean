import PrefixIsolation.Step

/-!
# Events

Admission, release, cancellation and slot resets keep the invariant, and so
does every reachable state.
-/

namespace PrefixIsolation

theorem selectFree_spec (B : Nat) (s : Slots) (free : List Nat) (prompt : List Tok) (enabled : Bool)
    {idx m : Nat} (h : selectFree B false s free prompt enabled = some (idx, m)) :
    idx < free.length ∧ (m = 0 ∨ m = prefixLen B (s.entry (free.getD idx 0)) prompt false) := by
  unfold selectFree at h
  by_cases he : free.isEmpty
  · simp [he] at h
  · have hlen : 0 < free.length := by
      cases free with
      | nil => simp at he
      | cons _ _ => simp
    simp only [he, Bool.false_eq_true, ite_false] at h
    by_cases hen : enabled = false
    · subst hen
      simp only [Bool.not_false, ite_true, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨by omega, Or.inl rfl⟩
    · simp only [hen, Bool.not_true, Bool.false_eq_true, ite_false, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨h1, h2⟩ := h
      refine ⟨?_, Or.inr ?_⟩
      · rw [← h1]
        apply foldl_inv _ (fun (acc : Nat × Nat × Nat) => acc.1 < free.length)
        · simp only; omega
        · intro i hi acc hacc
          simp only [List.mem_reverse, List.mem_range] at hi
          split
          · simp only; omega
          · exact hacc
      · rw [← h2, ← h1]

theorem prefixLen_le (B : Nat) (e : SlotEntry) (prompt : List Tok) :
    prefixLen B e prompt false ≤ prompt.length := by
  by_cases hp : prompt = []
  · subst hp; simp [prefixLen]
  · exact Nat.le_of_lt ((prefixLen_spec B e prompt).2.2 hp)

theorem limit_onAcquire_le (s : Slots) (i m : Nat) : limit ((s.onAcquire i m).entry i) ≤ m ∨ m = 0 := by
  rw [entry_onAcquire]
  split
  · split
    · simp [limit]
    · split
      · left; simp only [limit, List.length_take]; omega
      · left; simp only [limit]; omega
  · rename_i h
    left
    rw [entry_none s i (by omega)]; simp [limit]

theorem limit_onAcquire_zero (s : Slots) (i : Nat) : limit ((s.onAcquire i 0).entry i) = 0 := by
  rw [entry_onAcquire]
  split
  · simp [limit]
  · rename_i h; rw [entry_none s i (by omega)]; simp [limit]

theorem getD_eq_getElem {l : List Nat} {i : Nat} (h : i < l.length) : l.getD i 0 = l[i] := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]

theorem perm_eraseIdx {l : List Nat} {i : Nat} (h : i < l.length) : l.Perm (l[i] :: l.eraseIdx i) := by
  rw [List.eraseIdx_eq_take_drop_succ]
  have : l = l.take i ++ l[i] :: l.drop (i + 1) := by
    rw [List.getElem_cons_drop h, List.take_append_drop]
  conv => lhs; rw [this]
  exact List.perm_middle

theorem Good.admit (cfg : Config) (ht : cfg.trust = false) {σ : State} (hg : Good cfg.B σ)
    (id : Nat) (prompt : List Tok) (hashes : List Nat) (enabled : Bool) :
    Good cfg.B (σ.step cfg (.admit id prompt hashes enabled)) := by
  simp only [State.step, Host.admit]
  split
  · exact hg
  · rename_i hid
    have hnone : σ.host.req? id = none := by simpa using hid
    split
    · exact hg
    · rename_i idx m hs
      rw [ht] at hs
      obtain ⟨hidx, hm⟩ := selectFree_spec cfg.B σ.host.slots σ.host.free prompt enabled hs
      rw [getD_eq_getElem hidx]
      generalize hsl : σ.host.free[idx] = slot
      have hsf : slot ∈ σ.host.free := hsl ▸ List.getElem_mem hidx
      have hne : ∀ r ∈ σ.host.reqs, r.slot ≠ slot := by
        intro r hr he
        exact (List.nodup_append.mp hg.slots).2.2 r.slot (List.mem_map_of_mem hr) slot hsf he
      have hm' : m = 0 ∨ m = prefixLen cfg.B (σ.host.slots.entry slot) prompt false := by
        rw [← hsl, ← getD_eq_getElem hidx]; exact hm
      refine ⟨hg.pool, hg.ledger.onAcquire _ _, ?_, ?_, ?_⟩
      · intro r hr hrf
        simp only [List.mem_append, List.mem_singleton] at hr
        rcases hr with hr | rfl
        · have hok := hg.reqs r hr hrf
          refine ⟨hok.own, ?_, hok.gen⟩
          simp only
          rw [entry_onAcquire_ne _ _ _ _ (Ne.symm (hne r hr))]
          exact hok.agree
        · refine ⟨fun j hj => absurd hj (Nat.not_lt_zero _), ?_, Or.inl rfl⟩
          simp only
          rcases hm' with rfl | rfl
          · exact AgreeP.zero _ (limit_onAcquire_zero _ _)
          · obtain ⟨-, h2, -⟩ := prefixLen_spec cfg.B (σ.host.slots.entry slot) prompt
            refine ⟨?_, Agree.onAcquire h2⟩
            rcases limit_onAcquire_le σ.host.slots slot (prefixLen cfg.B (σ.host.slots.entry slot) prompt false) with h | h
            · exact Nat.le_trans h (prefixLen_le _ _ _)
            · rw [h] at *
              rw [limit_onAcquire_zero]; exact Nat.zero_le _
      · simp only [List.map_append, List.map_cons, List.map_nil]
        rw [List.nodup_append]
        refine ⟨hg.ids, by simp, fun a ha b hb => ?_⟩
        simp only [List.mem_singleton] at hb
        subst hb
        obtain ⟨r, hr, rfl⟩ := List.mem_map.mp ha
        exact req?_none hnone r hr
      · simp only [List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.singleton_append]
        have hp : (σ.host.reqs.map Req.slot ++ slot :: σ.host.free.eraseIdx idx).Perm
            (σ.host.reqs.map Req.slot ++ σ.host.free) :=
          List.Perm.append_left _ (hsl ▸ (perm_eraseIdx hidx).symm)
        exact hg.slots.perm hp.symm

theorem Good.release {B : Nat} {σ : State} (hg : Good B σ) (id : Nat) :
    Good B { σ with host := σ.host.release id } := by
  unfold Host.release
  cases hq : σ.host.req? id with
  | none => exact hg
  | some r =>
    obtain ⟨hr, hid⟩ := req?_mem hq
    have hsub : (σ.host.reqs.filter (fun q => decide (q.id ≠ id))).Sublist σ.host.reqs := List.filter_sublist
    refine ⟨hg.pool, hg.ledger, fun q hq' hqf => hg.reqs q (hsub.subset hq') hqf, ?_, ?_⟩
    · exact hg.ids.sublist (hsub.map _)
    · simp only
      rw [← List.append_assoc, List.nodup_append]
      refine ⟨hg.slots.sublist ((hsub.map _).append_right _), by simp, fun a ha b hb => ?_⟩
      simp only [List.mem_singleton] at hb
      subst hb
      rcases List.mem_append.mp ha with ha | ha
      · obtain ⟨q, hq', he⟩ := List.mem_map.mp ha
        obtain ⟨hqm, hqi⟩ := List.mem_filter.mp hq'
        intro hs
        have : q = r := map_nodup_inj Req.slot _ (List.Nodup.sublist (List.sublist_append_left _ _) hg.slots)
          q r hqm hr (he.trans hs)
        subst this
        simp [hid] at hqi
      · intro hs
        exact (List.nodup_append.mp hg.slots).2.2 r.slot (List.mem_map_of_mem hr) a ha hs.symm

theorem Good.invalidate {B : Nat} {σ : State} (hg : Good B σ) (s : Nat) :
    Good B { σ with host := { σ.host with slots := σ.host.slots.invalidate s } } := by
  refine ⟨hg.pool, hg.ledger.invalidate s, fun r hr hrf => ?_, hg.ids, hg.slots⟩
  have hok := hg.reqs r hr hrf
  refine ⟨hok.own, ?_, hok.gen⟩
  simp only
  rw [entry_invalidate]
  split
  · exact AgreeP.zero _ (by simp [limit])
  · exact hok.agree

theorem Good.cancel {B : Nat} {σ : State} (hg : Good B σ) (id : Nat) :
    Good B { σ with host := σ.host.cancel id } := by
  unfold Host.cancel
  cases hq : σ.host.req? id with
  | none => exact hg
  | some r => exact (hg.invalidate r.slot).release id

theorem limit_reset (s : Slots) (j : Nat) : limit (s.reset.entry j) = 0 := by
  simp only [Slots.reset, Slots.entry, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases s.slots[j]? <;> simp [limit]

theorem Good.resetSlots {B : Nat} {σ : State} (hg : Good B σ) :
    Good B { σ with host := { σ.host with slots := σ.host.slots.reset } } := by
  refine ⟨hg.pool, LedgerOk.reset _, fun r hr hrf => ?_, hg.ids, hg.slots⟩
  have hok := hg.reqs r hr hrf
  exact ⟨hok.own, AgreeP.zero _ (limit_reset _ _), hok.gen⟩

theorem Good.init (B nslots capacity : Nat) : Good B (State.init nslots capacity) := by
  refine ⟨Pool.Inv.init B capacity _, ?_, by simp [State.init, Host.init], by simp [State.init, Host.init], ?_⟩
  · intro s j hj
    simp only [State.init, Host.init, Slots.entry, List.getD_eq_getElem?_getD, List.getElem?_replicate] at hj
    split at hj <;> simp [limit] at hj
  · simp only [State.init, Host.init, List.map_nil, List.nil_append]
    exact List.nodup_range.perm (List.reverse_perm _).symm

theorem Good.step (cfg : Config) (hc : cfg.Honest) {σ : State} (hg : Good cfg.B σ) (ev : Event) :
    Good cfg.B (σ.step cfg ev) := by
  cases ev with
  | admit id prompt hashes enabled => exact hg.admit cfg hc.1 id prompt hashes enabled
  | step parts out junk => exact hg.stepEv cfg hc parts out junk
  | release id => exact hg.release id
  | cancel id => exact hg.cancel id
  | resetSlots => exact hg.resetSlots

/-- Every state the model reaches from the initial one satisfies the invariant. -/
theorem good_run (cfg : Config) (hc : cfg.Honest) (nslots capacity : Nat) (evs : List Event) :
    Good cfg.B (run cfg (State.init nslots capacity) evs) :=
  foldl_inv (State.step cfg) (Good cfg.B) evs _ (Good.init cfg.B nslots capacity)
    (fun ev _ _ hg => hg.step cfg hc ev)

end PrefixIsolation
