import PrefixIsolation.Prepare

/-!
# Plan

The host loop of a step, against the device as the step finds it: every
plan's slot, after its own restores, holds its own rows `[0, start)`.
-/

namespace PrefixIsolation

/-! ## Requests -/

def Req.key (r : Req) : Nat × Nat := (r.id, r.slot)

theorem req?_mem {h : Host} {id : Nat} {r : Req} (hr : h.req? id = some r) : r ∈ h.reqs ∧ r.id = id := by
  unfold Host.req? at hr
  exact ⟨List.mem_of_find?_eq_some hr, by simpa using List.find?_some hr⟩

theorem req?_none {h : Host} {id : Nat} (hr : h.req? id = none) : ∀ r ∈ h.reqs, r.id ≠ id := by
  unfold Host.req? at hr
  intro r hm he
  exact (List.find?_eq_none.mp hr) r hm (by simp [he])

theorem req?_of_mem {h : Host} (hn : (h.reqs.map Req.id).Nodup) {r : Req} (hm : r ∈ h.reqs) :
    h.req? r.id = some r := by
  cases hf : h.req? r.id with
  | none => exact absurd rfl (req?_none hf r hm)
  | some q =>
    obtain ⟨hq, hqi⟩ := req?_mem hf
    rw [map_nodup_inj Req.id _ hn q r hq hm hqi]

theorem mem_setReq {h : Host} {r q : Req} (hq : q ∈ (h.setReq r).reqs) :
    q = r ∨ (q ∈ h.reqs ∧ q.id ≠ r.id) := by
  simp only [Host.setReq, List.mem_map] at hq
  obtain ⟨a, ha, rfl⟩ := hq
  by_cases he : a.id = r.id
  · simp [he]
  · simp [he, ha]

theorem mem_setReq_of {h : Host} {r q : Req} (hq : q ∈ h.reqs) (hne : q.id ≠ r.id) : q ∈ (h.setReq r).reqs := by
  simp only [Host.setReq, List.mem_map]
  exact ⟨q, hq, by simp [hne]⟩

theorem mem_setReq_self {h : Host} {r q : Req} (hq : q ∈ h.reqs) (he : q.id = r.id) : r ∈ (h.setReq r).reqs := by
  simp only [Host.setReq, List.mem_map]
  exact ⟨q, hq, by simp [he]⟩

theorem setReq_map {β : Type} (f : Req → β) {h : Host} {r : Req}
    (hf : ∀ q ∈ h.reqs, q.id = r.id → f q = f r) : (h.setReq r).reqs.map f = h.reqs.map f := by
  simp only [Host.setReq, List.map_map]
  apply List.map_congr_left
  intro q hq
  simp only [Function.comp]
  split
  · exact (hf q hq (by assumption)).symm
  · rfl

/-- With distinct keys, a request is the only one with its id, and with its slot. -/
theorem key_id {h : Host} {keys : List (Nat × Nat)} (hk : h.reqs.map Req.key = keys)
    (hn : (keys.map Prod.fst).Nodup) : (h.reqs.map Req.id).Nodup := by
  rw [← hk, List.map_map] at hn; exact hn

theorem key_slot {h : Host} {keys : List (Nat × Nat)} (hk : h.reqs.map Req.key = keys)
    (hn : (keys.map Prod.snd).Nodup) : (h.reqs.map Req.slot).Nodup := by
  rw [← hk, List.map_map] at hn; exact hn

/-! ## Plans -/

/-- `Match B d h pl r`: plan `pl` advances request `r` (as `h` holds it after
planning) over rows its slot holds, after its restores, as its own. -/
structure Match (B : Nat) (d : Dev) (h : Host) (pl : Plan) (r : Req) : Prop where
  id : pl.id = r.id
  slot : pl.slot = r.slot
  seq : pl.seq = r.seq
  next : pl.start + pl.k = r.next
  failed : r.failed = false
  own : own (restoreOne B d pl).kv pl.slot pl.seq pl.start
  agree : AgreeP (h.slots.entry r.slot) r.prompt
  gen : r.gen = [] ∨ r.prompt.length ≤ r.next
  restores : pl.restores = [] ∨ limit (h.slots.entry r.slot) = 0
  prompt : pl.prompt = true → r.gen = [] ∧ 1 ≤ r.next ∧ r.next ≤ r.prompt.length ∧
    (pl.last = true → r.next = r.prompt.length)
  decode : pl.prompt = false → pl.restores = []

theorem Match.congr {B : Nat} {d : Dev} {h h' : Host} {pl : Plan} {r : Req} (hm : Match B d h pl r)
    (hs : h'.slots = h.slots) : Match B d h' pl r :=
  { hm with agree := by rw [hs]; exact hm.agree, restores := by rw [hs]; exact hm.restores }

/-- `PlanInv` holds through the host loop of a step, with `acc` the plans so far. -/
structure PlanInv (B : Nat) (d : Dev) (K : List (Nat × Nat)) (F : List Nat) (seen : List Nat)
    (h : Host) (acc : List Plan) : Prop where
  pool : h.pool.Inv B d
  ledger : LedgerOk d.kv h.slots
  keys : h.reqs.map Req.key = K
  free : h.free = F
  nodupId : (K.map Prod.fst).Nodup
  nodupSlot : (K.map Prod.snd).Nodup
  accIds : (acc.map Plan.id).Nodup
  accSeen : ∀ pl ∈ acc, pl.id ∈ seen
  accMatch : ∀ pl ∈ acc, ∃ r ∈ h.reqs, Match B d h pl r
  reqs : ∀ r ∈ h.reqs, r.failed = false → (∃ pl ∈ acc, pl.id = r.id) ∨ ReqOk d.kv h.slots r

theorem PlanInv.ids {B : Nat} {d : Dev} {keys : List (Nat × Nat)} {free seen : List Nat} {h : Host}
    {acc : List Plan} (hi : PlanInv B d keys free seen h acc) : (h.reqs.map Req.id).Nodup :=
  key_id hi.keys hi.nodupId

theorem PlanInv.slots {B : Nat} {d : Dev} {keys : List (Nat × Nat)} {free seen : List Nat} {h : Host}
    {acc : List Plan} (hi : PlanInv B d keys free seen h acc) : (h.reqs.map Req.slot).Nodup :=
  key_slot hi.keys hi.nodupSlot

theorem PlanInv.weaken {B : Nat} {d : Dev} {keys : List (Nat × Nat)} {free seen : List Nat} {h : Host}
    {acc : List Plan} (hi : PlanInv B d keys free seen h acc) (x : Nat) :
    PlanInv B d keys free (x :: seen) h (acc ++ []) := by
  rw [List.append_nil]
  exact { hi with accSeen := fun pl hpl => List.mem_cons_of_mem _ (hi.accSeen pl hpl) }

theorem slot_ne {h : Host} (hn : (h.reqs.map Req.slot).Nodup) {q r : Req} (hq : q ∈ h.reqs) (hr : r ∈ h.reqs)
    (hne : q.id ≠ r.id) : q.slot ≠ r.slot := fun he => hne (by rw [map_nodup_inj Req.slot _ hn q r hq hr he])

/-- The common tail of plan1 for a prompt chunk, after prepare. -/
theorem plan1_prompt_tail {B : Nat} {d : Dev} {keys : List (Nat × Nat)} {free seen : List Nat}
    {h h' : Host} {acc : List Plan} {r r' : Req} {rs : List (Nat × Nat)}
    (hi : PlanInv B d keys free seen h acc) (hr : r ∈ h.reqs) (hs : r.id ∉ seen) (hf : r.failed = false)
    (hg : r.gen = []) (hpo : PrepOk B d h h' r r' rs) (k : Nat) (hk : k ≠ 0) (hlt : r'.next < r'.prompt.length)
    (isFirst commit enabled : Bool) (prep : Option Prep) :
    PlanInv B d keys free (r.id :: seen)
      (h'.setReq { r' with next := r'.next + min k (r'.prompt.length - r'.next) })
      (acc ++ [{ id := r.id, slot := r'.slot, seq := r'.prompt, start := r'.next,
                 k := min k (r'.prompt.length - r'.next), isFirst := isFirst, restores := rs,
                 last := decide (r'.next + min k (r'.prompt.length - r'.next) = r'.prompt.length),
                 commit := commit, enabled := enabled, prep := prep }]) := by
  have hids := hi.ids
  have hsl := hi.slots
  generalize hr'' : { r' with next := r'.next + min k (r'.prompt.length - r'.next) } = r''
  have e1 : r''.id = r.id := by rw [← hr'', ← hpo.id]
  have e2 : r''.slot = r.slot := by rw [← hr'', ← hpo.slot]
  have e3 : r''.prompt = r.prompt := by rw [← hr'', ← hpo.prompt]
  have e4 : r''.gen = [] := by rw [← hr'', ← hg, ← hpo.gen]
  have e5 : r''.failed = false := by rw [← hr'', ← hf, ← hpo.failed]
  have e6 : r''.next = r'.next + min k (r'.prompt.length - r'.next) := by rw [← hr'']
  have hreqs' : h'.reqs = h.reqs := hpo.reqs
  have hrs : ∀ q ∈ h.reqs, q.id = r''.id → q = r := fun q hq he =>
    map_nodup_inj Req.id _ hids q r hq hr (by rw [he, e1])
  -- other requests keep their slots' entries
  have hent : ∀ q ∈ h.reqs, q.id ≠ r.id →
      (h'.setReq r'').slots.entry q.slot = h.slots.entry q.slot := fun q hq hne =>
    hpo.frame q.slot (slot_ne hsl hq hr hne)
  refine ⟨hpo.pool, hpo.ledger, ?_, hpo.free ▸ hi.free, hi.nodupId, hi.nodupSlot, ?_, ?_, ?_, ?_⟩
  · show (h'.setReq r'').reqs.map Req.key = keys
    rw [setReq_map, hreqs', hi.keys]
    intro q hq he
    rw [hreqs'] at hq
    rw [hrs q hq he]
    simp [Req.key, e1, e2]
  · rw [List.map_append, List.nodup_append]
    refine ⟨hi.accIds, by simp, fun a ha b hb => ?_⟩
    simp only [List.map_cons, List.map_nil, List.mem_singleton] at hb
    obtain ⟨pl, hpl, rfl⟩ := List.mem_map.mp ha
    intro he
    have := hi.accSeen pl hpl
    rw [he, hb] at this
    exact hs this
  · intro pl hpl
    rcases List.mem_append.mp hpl with hpl | hpl
    · exact List.mem_cons_of_mem _ (hi.accSeen pl hpl)
    · simp only [List.mem_singleton] at hpl; subst hpl; exact List.mem_cons_self
  · intro pl hpl
    rcases List.mem_append.mp hpl with hpl | hpl
    · obtain ⟨q, hq, hm⟩ := hi.accMatch pl hpl
      have hne : q.id ≠ r.id := fun he => hs (he ▸ hm.id ▸ hi.accSeen pl hpl)
      refine ⟨q, mem_setReq_of (hreqs' ▸ hq) (by rw [e1]; exact hne), ?_⟩
      exact { hm with agree := by rw [hent q hq hne]; exact hm.agree,
                      restores := by rw [hent q hq hne]; exact hm.restores }
    · simp only [List.mem_singleton] at hpl
      subst hpl
      refine ⟨r'', mem_setReq_self (hreqs' ▸ hr) e1.symm, ?_⟩
      have hsl' : (h'.setReq r'').slots = h'.slots := rfl
      refine ⟨e1.symm, by rw [e2, hpo.slot], ?_, e6.symm, e5, ?_, ?_, Or.inl e4, ?_, ?_, fun h => by simp at h⟩
      · simp [Req.seq, e3, e4, hpo.prompt]
      · simp only [restoreOne]
        rw [hpo.slot, hpo.prompt]; exact hpo.own
      · rw [hsl', e2, e3]; exact hpo.agree
      · rw [hsl', e2]; exact hpo.restores
      · intro _
        refine ⟨e4, by rw [e6]; omega, by rw [e6, e3, ← hpo.prompt]; omega, fun hl => ?_⟩
        rw [e6, e3, ← hpo.prompt]; simpa using hl
  · intro q hq hqf
    rcases mem_setReq hq with rfl | ⟨hq, hne⟩
    · exact Or.inl ⟨_, List.mem_append_right _ List.mem_cons_self, e1.symm⟩
    · rw [hreqs'] at hq
      rw [e1] at hne
      rcases hi.reqs q hq hqf with ⟨pl, hpl, he⟩ | hok
      · exact Or.inl ⟨pl, List.mem_append_left _ hpl, he⟩
      · refine Or.inr ⟨hok.own, ?_, hok.gen⟩
        rw [hent q hq hne]; exact hok.agree

theorem PrepOk.refl {B : Nat} {d : Dev} {h : Host} {r : Req} (hp : h.pool.Inv B d)
    (hl : LedgerOk d.kv h.slots) (hr : ReqOk d.kv h.slots r) (hc : r.checked = true) (hg : r.gen = [])
    (hn : r.next < r.prompt.length) : PrepOk B d h h r r [] :=
  ⟨hp, hl, rfl, rfl, fun _ _ => rfl, rfl, rfl, rfl, rfl, rfl, hc,
    by simpa [Req.seq, hg] using hr.own, hn, hr.agree, Or.inl rfl⟩

theorem plan1_spec (cfg : Config) (ht : cfg.trust = false) {d : Dev} {K : List (Nat × Nat)}
    {F seen : List Nat} {h : Host} {acc : List Plan} (hi : PlanInv cfg.B d K F seen h acc)
    (p : Part) (hs : p.id ∉ seen) :
    PlanInv cfg.B d K F (p.id :: seen) (h.plan1 cfg p).1 (acc ++ (h.plan1 cfg p).2.toList) := by
  cases p with
  | prompt id k enabled commit =>
    simp only [Part.id] at hs ⊢
    cases hq : h.req? id with
    | none => simp only [Host.plan1, hq]; exact hi.weaken _
    | some r =>
      obtain ⟨hr, rfl⟩ := req?_mem hq
      by_cases hskip : r.failed = true ∨ r.prompt.length ≤ r.next ∨ k = 0
      · simp only [Host.plan1, hq, hskip, ite_true]; exact hi.weaken _
      · simp only [Host.plan1, hq, hskip, ite_false]
        have hf : r.failed = false := by simp_all
        have hn : r.next < r.prompt.length := by omega
        have hk : k ≠ 0 := by omega
        have hok : ReqOk d.kv h.slots r := by
          rcases hi.reqs r hr hf with ⟨pl, hpl, he⟩ | hok
          · exact absurd (he ▸ hi.accSeen pl hpl) hs
          · exact hok
        have hg : r.gen = [] := by rcases hok.gen with h | h; exact h; omega
        cases hc : r.checked with
        | false =>
          simp only [Bool.not_false, ite_true]
          have hpo := prepare_spec cfg ht enabled hi.pool hi.ledger hok hn
          generalize h.prepare cfg r enabled = X at hpo
          obtain ⟨h', r', pr, rs⟩ := X
          simp only at hpo ⊢
          have hlt : r'.next < r'.prompt.length := by rw [hpo.prompt]; exact hpo.lt
          exact plan1_prompt_tail hi hr hs hf hg hpo k hk hlt _ _ _ _
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ite_false]
          exact plan1_prompt_tail hi hr hs hf hg (PrepOk.refl hi.pool hi.ledger hok hc hg hn) k hk hn _ _ _ _
  | decode id tok =>
    simp only [Part.id] at hs ⊢
    cases hq : h.req? id with
    | none => simp only [Host.plan1, hq]; exact hi.weaken _
    | some r =>
      obtain ⟨hr, rfl⟩ := req?_mem hq
      by_cases hskip : r.failed = true ∨ (!r.checked) = true ∨ r.next < r.prompt.length ∨ r.next ≠ r.seq.length
      · simp only [Host.plan1, hq, hskip, ite_true]; exact hi.weaken _
      · simp only [Host.plan1, hq, hskip, ite_false]
        have hf : r.failed = false := by simp_all
        have hn : r.prompt.length ≤ r.next := by omega
        have hsq : r.next = r.seq.length := by simp_all
        have hok : ReqOk d.kv h.slots r := by
          rcases hi.reqs r hr hf with ⟨pl, hpl, he⟩ | hok
          · exact absurd (he ▸ hi.accSeen pl hpl) hs
          · exact hok
        have hids := hi.ids
        have hsl := hi.slots
        generalize hr'' : { r with gen := r.gen ++ [tok], next := r.next + 1 } = r''
        have e1 : r''.id = r.id := by rw [← hr'']
        have e2 : r''.slot = r.slot := by rw [← hr'']
        have e3 : r''.prompt = r.prompt := by rw [← hr'']
        have e5 : r''.failed = false := by rw [← hr'', ← hf]
        have e6 : r''.next = r.next + 1 := by rw [← hr'']
        have e7 : r''.seq = r.seq ++ [tok] := by rw [← hr'']; simp [Req.seq]
        have hrs : ∀ q ∈ h.reqs, q.id = r''.id → q = r := fun q hq he =>
          map_nodup_inj Req.id _ hids q r hq hr (by rw [he, e1])
        refine ⟨hi.pool, hi.ledger, ?_, hi.free, hi.nodupId, hi.nodupSlot, ?_, ?_, ?_, ?_⟩
        · rw [setReq_map, hi.keys]
          intro q hq he
          rw [hrs q hq he]
          simp [Req.key, e1, e2]
        · rw [List.map_append, List.nodup_append]
          refine ⟨hi.accIds, by simp, fun a ha b hb => ?_⟩
          simp only [Option.toList, List.map_cons, List.map_nil, List.mem_singleton] at hb
          obtain ⟨pl, hpl, rfl⟩ := List.mem_map.mp ha
          intro he
          have := hi.accSeen pl hpl
          rw [he, hb] at this
          exact hs this
        · intro pl hpl
          rcases List.mem_append.mp hpl with hpl | hpl
          · exact List.mem_cons_of_mem _ (hi.accSeen pl hpl)
          · simp only [Option.toList, List.mem_singleton] at hpl; subst hpl; exact List.mem_cons_self
        · intro pl hpl
          rcases List.mem_append.mp hpl with hpl | hpl
          · obtain ⟨q, hq, hm⟩ := hi.accMatch pl hpl
            have hne : q.id ≠ r.id := fun he => hs (he ▸ hm.id ▸ hi.accSeen pl hpl)
            exact ⟨q, mem_setReq_of hq (by rw [e1]; exact hne), hm.congr rfl⟩
          · simp only [Option.toList, List.mem_singleton] at hpl
            subst hpl
            refine ⟨r'', mem_setReq_self hr e1.symm, ⟨e1.symm, e2.symm, by rw [← hr''], by rw [e6], e5,
              ?_, by rw [e2, e3]; exact hok.agree, Or.inr (by rw [e3, e6]; omega), Or.inl rfl, fun h => by simp at h,
              fun _ => rfl⟩⟩
            intro j hj
            simp only [restoreOne, List.foldl_nil] at hj ⊢
            rw [hok.own j hj, ← hr'']
            simp only [Req.seq] at hsq ⊢
            rw [← List.append_assoc, List.take_append_of_le_length (l₁ := r.prompt ++ r.gen) (l₂ := [tok])
              (by rw [← hsq]; omega)]
        · intro q hq hqf
          rcases mem_setReq hq with rfl | ⟨hq, hne⟩
          · exact Or.inl ⟨_, List.mem_append_right _ List.mem_cons_self, e1.symm⟩
          · rw [e1] at hne
            rcases hi.reqs q hq hqf with ⟨pl, hpl, he⟩ | hok
            · exact Or.inl ⟨pl, List.mem_append_left _ hpl, he⟩
            · exact Or.inr hok

theorem planFrom_spec (cfg : Config) (ht : cfg.trust = false) {d : Dev} {K : List (Nat × Nat)} {F : List Nat} :
    ∀ (ps : List Part) (seen : List Nat) (h : Host) (acc : List Plan), PlanInv cfg.B d K F seen h acc →
      ∃ seen', PlanInv cfg.B d K F seen' (h.planFrom cfg seen ps).1 (acc ++ (h.planFrom cfg seen ps).2) := by
  intro ps
  induction ps with
  | nil => intro seen h acc hi; exact ⟨seen, by simpa [Host.planFrom] using hi⟩
  | cons p ps ih =>
    intro seen h acc hi
    simp only [Host.planFrom]
    split
    · exact ih seen h acc hi
    · rename_i hs
      have h1 := plan1_spec cfg ht hi p hs
      generalize h.plan1 cfg p = X at h1
      obtain ⟨h1', o⟩ := X
      obtain ⟨seen', h2⟩ := ih _ _ _ h1
      exact ⟨seen', by simpa [List.append_assoc] using h2⟩

/-- The plans of a step hold distinct slots. -/
theorem PlanInv.planSlots {B : Nat} {d : Dev} {K : List (Nat × Nat)} {F seen : List Nat} {h : Host}
    {acc : List Plan} (hi : PlanInv B d K F seen h acc) : (acc.map Plan.slot).Nodup := by
  have hids := hi.ids
  have hsl := hi.slots
  have key : ∀ (l : List Plan), (l.map Plan.id).Nodup → (∀ pl ∈ l, ∃ r ∈ h.reqs, Match B d h pl r) →
      (l.map Plan.slot).Nodup := by
    intro l
    induction l with
    | nil => intro _ _; simp
    | cons pl l ih =>
      intro hn hm
      simp only [List.map_cons, List.nodup_cons] at hn ⊢
      refine ⟨fun hmem => ?_, ih hn.2 (fun q hq => hm q (List.mem_cons_of_mem _ hq))⟩
      obtain ⟨q, hq, hqs⟩ := List.mem_map.mp hmem
      obtain ⟨r1, hr1, m1⟩ := hm pl List.mem_cons_self
      obtain ⟨r2, hr2, m2⟩ := hm q (List.mem_cons_of_mem _ hq)
      have : r2 = r1 := map_nodup_inj Req.slot _ hsl r2 r1 hr2 hr1 (by rw [← m1.slot, ← m2.slot]; exact hqs)
      exact hn.1 (List.mem_map.mpr ⟨q, hq, by rw [m2.id, m1.id, this]⟩)
  exact key acc hi.accIds hi.accMatch

end PrefixIsolation
