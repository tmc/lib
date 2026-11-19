import PrefixIsolation.Plan

/-!
# Step

The stores, the device step and finish, and the invariant every reachable
state satisfies.
-/

namespace PrefixIsolation

theorem copies_cons (B : Nat) (d : Dev) (st : Store) (sts : List Store) :
    copies B d (st :: sts) = copies B (st.writes.foldl (copy1 B st.slot st.seq) d) sts := rfl

theorem copies_kv (B : Nat) : ∀ (sts : List Store) (d : Dev), (copies B d sts).kv = d.kv := by
  intro sts
  induction sts with
  | nil => intro d; rfl
  | cons st sts ih => intro d; rw [copies_cons, ih, copies1_kv]

/-- What a prompt chunk's stores need: its rows are its own through its end. -/
def StoreOk (d : Dev) (pl : Plan) : Prop :=
  own d.kv pl.slot pl.seq (pl.start + pl.k) ∧ 1 ≤ pl.start + pl.k ∧ pl.start + pl.k ≤ pl.seq.length

theorem stores_spec (cfg : Config) :
    ∀ (pls : List Plan) (h : Host) (d : Dev), h.pool.Inv cfg.B d →
      (∀ pl ∈ pls, pl.prompt = true → pl.enabled = true → StoreOk d pl) →
      (h.stores cfg pls).1.slots = h.slots ∧ (h.stores cfg pls).1.reqs = h.reqs ∧
      (h.stores cfg pls).1.free = h.free ∧
      (h.stores cfg pls).1.pool.Inv cfg.B (copies cfg.B d (h.stores cfg pls).2) := by
  intro pls
  induction pls with
  | nil => intro h d hi _; exact ⟨rfl, rfl, rfl, hi⟩
  | cons pl pls ih =>
    intro h d hi hst
    have hst' : ∀ q ∈ pls, q.prompt = true → q.enabled = true → StoreOk d q :=
      fun q hq => hst q (List.mem_cons_of_mem _ hq)
    simp only [Host.stores]
    split
    · exact ih h d hi hst'
    · rename_i hc
      have hp : pl.prompt = true := by cases h : pl.prompt <;> simp_all
      have he : pl.enabled = true := by cases h : pl.enabled <;> simp_all
      obtain ⟨ho, h1, h2⟩ := hst pl List.mem_cons_self hp he
      have hsb := storeBlocks_spec (pk := cfg.pick) (p := h.pool) (d := d) (s := pl.slot)
        (((h.req? pl.id).map (·.hashes)).getD []) (pl.start + pl.k) hi ho h1 h2
      generalize storeBlocks cfg.B cfg.pick h.pool pl.seq (((h.req? pl.id).map (·.hashes)).getD [])
        (pl.start + pl.k) = X at hsb
      obtain ⟨pool, ws⟩ := X
      simp only at hsb ⊢
      have hst'' : ∀ q ∈ pls, q.prompt = true → q.enabled = true →
          StoreOk (ws.foldl (copy1 cfg.B pl.slot pl.seq) d) q := by
        intro q hq hqp hqe
        have := hst' q hq hqp hqe
        unfold StoreOk at this ⊢
        rw [copies1_kv]; exact this
      obtain ⟨i1, i2, i3, i4⟩ := ih { h with pool } _ hsb hst''
      refine ⟨i1, i2, i3, ?_⟩
      split
      · rename_i hw
        have : ws = [] := List.isEmpty_iff.mp hw
        subst this
        exact i4
      · rw [copies_cons]; exact i4

/-! ## finish -/

/-- The slot update finish makes on success for one plan. -/
def okSlots (sl : Slots) (pl : Plan) : Slots :=
  if pl.prompt ∧ pl.last then
    if pl.enabled ∧ pl.commit then sl.commit pl.slot pl.seq else sl.invalidate pl.slot
  else sl

theorem finish_ok_fold : ∀ (pls : List Plan) (h : Host),
    pls.foldl (fun h pl =>
      if pl.prompt ∧ pl.last then
        { h with slots := if pl.enabled ∧ pl.commit then h.slots.commit pl.slot pl.seq else h.slots.invalidate pl.slot }
      else h) h = { h with slots := pls.foldl okSlots h.slots } := by
  intro pls
  induction pls with
  | nil => intro h; rfl
  | cons pl pls ih =>
    intro h
    simp only [List.foldl_cons]
    rw [ih]
    simp only [okSlots]
    split <;> rfl

theorem finish_ok (cfg : Config) (h : Host) (pls : List Plan) (sts : List Store) :
    h.finish cfg pls sts .ok = { h with slots := pls.foldl okSlots h.slots } :=
  finish_ok_fold pls h

theorem foldl_inv {α β : Type} (f : β → α → β) (P : β → Prop) :
    ∀ (l : List α) (b : β), P b → (∀ a ∈ l, ∀ b, P b → P (f b a)) → P (l.foldl f b) := by
  intro l
  induction l with
  | nil => intro b hb _; exact hb
  | cons a l ih =>
    intro b hb hs
    exact ih _ (hs a List.mem_cons_self b hb) (fun a' ha' => hs a' (List.mem_cons_of_mem _ ha'))

/-- The failure fold: invalidate each plan's slot and fail its request. -/
def failOne (h : Host) (pl : Plan) : Host :=
  match h.req? pl.id with
  | some r => { h with slots := h.slots.invalidate pl.slot }.setReq { r with failed := true }
  | none => { h with slots := h.slots.invalidate pl.slot }

/-- abortPrefixStep: reset the pool when stores are pending. -/
def failStart (pending : Bool) (sts : List Store) (h : Host) : Host :=
  if pending && !sts.isEmpty then { h with pool := h.pool.reset, ctr := {} } else h

def pendingOf (cfg : Config) : Outcome → Bool
  | .failRestore | .failCompute => true
  | .failStore => cfg.flushReset
  | _ => false

theorem finish_fail (cfg : Config) (h : Host) (pls : List Plan) (sts : List Store) (out : Outcome)
    (ho : out ≠ .ok) :
    h.finish cfg pls sts out = pls.foldl failOne (failStart (pendingOf cfg out) sts h) := by
  cases out <;> first | exact absurd rfl ho | rfl

theorem failOne_pool (h : Host) (pl : Plan) : (failOne h pl).pool = h.pool := by
  unfold failOne; cases h.req? pl.id <;> rfl

theorem failOne_free (h : Host) (pl : Plan) : (failOne h pl).free = h.free := by
  unfold failOne; cases h.req? pl.id <;> rfl

theorem failOne_slots (h : Host) (pl : Plan) : (failOne h pl).slots = h.slots.invalidate pl.slot := by
  unfold failOne; cases h.req? pl.id <;> rfl

theorem failOne_keys (h : Host) (pl : Plan) (hn : (h.reqs.map Req.id).Nodup) :
    (failOne h pl).reqs.map Req.key = h.reqs.map Req.key := by
  unfold failOne
  cases hr : h.req? pl.id with
  | none => rfl
  | some r =>
    obtain ⟨hm, hid⟩ := req?_mem hr
    apply setReq_map
    intro q hq he
    have : q = r := map_nodup_inj Req.id _ hn q r hq hm he
    subst this; rfl

theorem failOne_reqs (h : Host) (pl : Plan) (hex : ∃ r ∈ h.reqs, r.id = pl.id) :
    ∀ r ∈ (failOne h pl).reqs, r.failed = false → r ∈ h.reqs ∧ r.id ≠ pl.id := by
  intro q hq hqf
  unfold failOne at hq
  cases hr : h.req? pl.id with
  | some r =>
    rw [hr] at hq
    obtain ⟨hm, hid⟩ := req?_mem hr
    rcases mem_setReq hq with rfl | ⟨hq, hne⟩
    · simp at hqf
    · exact ⟨hq, by rw [← hid]; exact hne⟩
  | none =>
    obtain ⟨r, hm, hid⟩ := hex
    exact absurd hid (req?_none hr r hm)

theorem keys_ids {h h' : Host} (hk : h'.reqs.map Req.key = h.reqs.map Req.key) :
    h'.reqs.map Req.id = h.reqs.map Req.id := by
  have := congrArg (List.map Prod.fst) hk
  rw [List.map_map, List.map_map] at this; exact this

theorem keys_slots {h h' : Host} (hk : h'.reqs.map Req.key = h.reqs.map Req.key) :
    h'.reqs.map Req.slot = h.reqs.map Req.slot := by
  have := congrArg (List.map Prod.snd) hk
  rw [List.map_map, List.map_map] at this; exact this

theorem failFold_spec : ∀ (pls : List Plan) (h : Host), (h.reqs.map Req.id).Nodup →
    (∀ pl ∈ pls, ∃ r ∈ h.reqs, r.id = pl.id) →
    (pls.foldl failOne h).pool = h.pool ∧ (pls.foldl failOne h).free = h.free ∧
    (pls.foldl failOne h).reqs.map Req.key = h.reqs.map Req.key ∧
    (∀ r ∈ (pls.foldl failOne h).reqs, r.failed = false → r ∈ h.reqs ∧ ∀ pl ∈ pls, r.id ≠ pl.id) ∧
    (∀ s, (∃ pl ∈ pls, pl.slot = s) → limit ((pls.foldl failOne h).slots.entry s) = 0) ∧
    (∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → (pls.foldl failOne h).slots.entry s = h.slots.entry s) := by
  intro pls
  induction pls with
  | nil => intro h _ _; exact ⟨rfl, rfl, rfl, fun r hr _ => ⟨hr, by simp⟩, by simp, fun _ _ => rfl⟩
  | cons pl pls ih =>
    intro h hn hex
    have hk1 := failOne_keys h pl hn
    have hn1 : ((failOne h pl).reqs.map Req.id).Nodup := by rw [keys_ids hk1]; exact hn
    have hex1 : ∀ q ∈ pls, ∃ r ∈ (failOne h pl).reqs, r.id = q.id := by
      intro q hq
      obtain ⟨r, hr, hid⟩ := hex q (List.mem_cons_of_mem _ hq)
      have : r.id ∈ (failOne h pl).reqs.map Req.id := by rw [keys_ids hk1]; exact List.mem_map_of_mem hr
      obtain ⟨r', hr', he⟩ := List.mem_map.mp this
      exact ⟨r', hr', he.trans hid⟩
    obtain ⟨i1, i2, i3, i4, i5, i6⟩ := ih (failOne h pl) hn1 hex1
    simp only [List.foldl_cons]
    refine ⟨i1.trans (failOne_pool _ _), i2.trans (failOne_free _ _), i3.trans hk1, ?_, ?_, ?_⟩
    · intro r hr hrf
      obtain ⟨hr1, hne⟩ := i4 r hr hrf
      obtain ⟨hr0, hne0⟩ := failOne_reqs h pl (hex pl List.mem_cons_self) r hr1 hrf
      refine ⟨hr0, fun q hq => ?_⟩
      rcases List.mem_cons.mp hq with rfl | hq
      · exact hne0
      · exact hne q hq
    · intro s ⟨q, hq, hqs⟩
      rcases List.mem_cons.mp hq with rfl | hq
      · by_cases hall : ∃ pl ∈ pls, pl.slot = s
        · exact i5 s hall
        · rw [i6 s (fun pl hpl he => hall ⟨pl, hpl, he⟩), failOne_slots, ← hqs]
          exact limit_invalidate _ _
      · exact i5 s ⟨q, hq, hqs⟩
    · intro s hs
      rw [i6 s (fun q hq => hs q (List.mem_cons_of_mem _ hq)), failOne_slots]
      exact entry_invalidate_ne _ _ _ (fun he => hs pl List.mem_cons_self he.symm)

/-! ## The invariant -/

/-- `Good B σ`: the pool's blocks hold the rows their contexts describe, each
slot's ledger describes its rows, every live request's rows `[0, next)` are
its own, and requests hold distinct ids and slots, distinct from the free list. -/
structure Good (B : Nat) (σ : State) : Prop where
  pool : σ.host.pool.Inv B σ.dev
  ledger : LedgerOk σ.dev.kv σ.host.slots
  reqs : ∀ r ∈ σ.host.reqs, r.failed = false → ReqOk σ.dev.kv σ.host.slots r
  ids : (σ.host.reqs.map Req.id).Nodup
  slots : (σ.host.reqs.map Req.slot ++ σ.host.free).Nodup

theorem Good.planInv {B : Nat} {σ : State} (hg : Good B σ) :
    PlanInv B σ.dev (σ.host.reqs.map Req.key) σ.host.free [] σ.host [] :=
  ⟨hg.pool, hg.ledger, rfl, rfl, by rw [List.map_map]; exact hg.ids,
    by rw [List.map_map]; exact List.Nodup.sublist (List.sublist_append_left _ _) hg.slots,
    by simp, by simp, by simp, fun r hr hf => Or.inr (hg.reqs r hr hf)⟩

theorem Good.plan (cfg : Config) (ht : cfg.trust = false) {σ : State} (hg : Good cfg.B σ)
    (parts : List Part) :
    ∃ seen, PlanInv cfg.B σ.dev (σ.host.reqs.map Req.key) σ.host.free seen
      (σ.host.plan cfg parts).1 (σ.host.plan cfg parts).2 := by
  obtain ⟨seen, h⟩ := planFrom_spec cfg ht parts [] σ.host [] hg.planInv
  exact ⟨seen, by simpa [Host.plan] using h⟩

section
variable {B : Nat} {d : Dev} {K : List (Nat × Nat)} {F seen : List Nat} {h : Host} {pls : List Plan}

theorem PlanInv.restored (hi : PlanInv B d K F seen h pls) :
    ∀ pl ∈ pls, own (restores B d pls).kv pl.slot pl.seq pl.start := by
  intro pl hpl
  obtain ⟨r, hr, hm⟩ := hi.accMatch pl hpl
  intro j hj
  rw [restores_slot B pls hi.planSlots d pl hpl]
  exact hm.own j hj

theorem PlanInv.plan_of (hi : PlanInv B d K F seen h pls) {r : Req} (hr : r ∈ h.reqs) {pl : Plan}
    (hpl : pl ∈ pls) (he : pl.id = r.id) : Match B d h pl r := by
  obtain ⟨r0, hr0, hm⟩ := hi.accMatch pl hpl
  have : r0 = r := map_nodup_inj Req.id _ hi.ids r0 r hr0 hr (by rw [← hm.id, he])
  subst this; exact hm

theorem PlanInv.noplan (hi : PlanInv B d K F seen h pls) {r : Req} (hr : r ∈ h.reqs)
    (hf : r.failed = false) (hn : ∀ pl ∈ pls, pl.id ≠ r.id) :
    ReqOk d.kv h.slots r ∧ ∀ pl ∈ pls, pl.slot ≠ r.slot := by
  refine ⟨?_, fun pl hpl => ?_⟩
  · rcases hi.reqs r hr hf with ⟨pl, hpl, he⟩ | hok
    · exact absurd he (hn pl hpl)
    · exact hok
  · obtain ⟨r0, hr0, hm⟩ := hi.accMatch pl hpl
    rw [hm.slot]
    exact slot_ne hi.slots hr0 hr (by rw [← hm.id]; exact hn pl hpl)

theorem PlanInv.frame2 (hi : PlanInv B d K F seen h pls) :
    ∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → (compute (restores B d pls) pls).kv s = d.kv s := by
  intro s hs
  obtain ⟨-, -, -, c4, -⟩ := compute_spec pls (restores B d pls) hi.planSlots hi.restored
  rw [c4 s hs]
  exact (restores_frame B pls d).2.2 s hs

theorem PlanInv.own2 (hi : PlanInv B d K F seen h pls) :
    ∀ pl ∈ pls, own (compute (restores B d pls) pls).kv pl.slot pl.seq (pl.start + pl.k) :=
  (compute_spec pls (restores B d pls) hi.planSlots hi.restored).2.2.1

theorem PlanInv.ledger2 (hi : PlanInv B d K F seen h pls) :
    LedgerOk (compute (restores B d pls) pls).kv h.slots := by
  obtain ⟨-, -, c3, -, c5⟩ := compute_spec pls (restores B d pls) hi.planSlots hi.restored
  intro s
  by_cases hs : ∃ pl ∈ pls, pl.slot = s
  · obtain ⟨pl, hpl, rfl⟩ := hs
    obtain ⟨r, hr, hm⟩ := hi.accMatch pl hpl
    intro j hj
    rw [hm.slot] at hj ⊢
    by_cases hjk : j < pl.start + pl.k
    · by_cases hjs : pl.start ≤ j
      · rw [← hm.slot, c3 pl hpl j hjk, hm.seq, Req.seq, hm.slot, (hm.agree).row hj]
      · rw [← hm.slot, c5 pl hpl j (by omega), restores_slot B pls hi.planSlots d pl hpl,
          hm.own j (by omega), hm.seq, Req.seq, hm.slot, (hm.agree).row hj]
    · rw [← hm.slot, c5 pl hpl j (by omega), restores_slot B pls hi.planSlots d pl hpl]
      rcases hm.restores with hr0 | hl0
      · simp only [restoreOne, hr0, List.foldl_nil]
        rw [hm.slot]; exact hi.ledger r.slot j hj
      · omega
  · intro j hj
    rw [hi.frame2 s (fun pl hpl he => hs ⟨pl, hpl, he⟩)]
    exact hi.ledger s j hj

theorem PlanInv.seq_prompt (hi : PlanInv B d K F seen h pls) {pl : Plan} (hpl : pl ∈ pls)
    (hp : pl.prompt = true) : ∃ r ∈ h.reqs, Match B d h pl r ∧ pl.seq = r.prompt ∧ pl.start + pl.k = r.next ∧
      1 ≤ r.next ∧ r.next ≤ r.prompt.length ∧ (pl.last = true → r.next = r.prompt.length) := by
  obtain ⟨r, hr, hm⟩ := hi.accMatch pl hpl
  obtain ⟨g, h1, h2, h3⟩ := hm.prompt hp
  exact ⟨r, hr, hm, by rw [hm.seq, Req.seq, g, List.append_nil], hm.next, h1, h2, h3⟩

theorem PlanInv.storeOk (hi : PlanInv B d K F seen h pls) :
    ∀ pl ∈ pls, pl.prompt = true → pl.enabled = true → StoreOk (compute (restores B d pls) pls) pl := by
  intro pl hpl hp _
  obtain ⟨r, -, -, hs, hn, h1, h2, -⟩ := hi.seq_prompt hpl hp
  exact ⟨hi.own2 pl hpl, by omega, by rw [hs]; omega⟩

end

theorem good_ok (cfg : Config) {σ : State} {h1 h2 : Host} {pls : List Plan} {sts : List Store}
    {seen : List Nat} (hi : PlanInv cfg.B σ.dev (σ.host.reqs.map Req.key) σ.host.free seen h1 pls)
    (hs : h2.slots = h1.slots) (hr : h2.reqs = h1.reqs) (hf : h2.free = h1.free)
    (hp : h2.pool.Inv cfg.B (copies cfg.B (compute (restores cfg.B σ.dev pls) pls) sts))
    (hsl0 : (σ.host.reqs.map Req.slot ++ σ.host.free).Nodup) :
    Good cfg.B { host := { h2 with slots := pls.foldl okSlots h2.slots },
                 dev := copies cfg.B (compute (restores cfg.B σ.dev pls) pls) sts } := by
  have hkv := copies_kv cfg.B sts (compute (restores cfg.B σ.dev pls) pls)
  have hl2 := hi.ledger2
  have ho2 := hi.own2
  have hfr := hi.frame2
  generalize compute (restores cfg.B σ.dev pls) pls = d2 at hkv hp hl2 ho2 hfr
  -- the ledger and every live request's agreement, through finish
  let P : Slots → Prop := fun sl =>
    LedgerOk d2.kv sl ∧ ∀ r ∈ h1.reqs, r.failed = false → AgreeP (sl.entry r.slot) r.prompt
  have hP0 : P h1.slots := by
    refine ⟨hl2, fun r hr hrf => ?_⟩
    by_cases he : ∃ pl ∈ pls, pl.id = r.id
    · obtain ⟨pl, hm, he⟩ := he; exact (hi.plan_of hr hm he).agree
    · exact (hi.noplan hr hrf (fun pl hm h => he ⟨pl, hm, h⟩)).1.agree
  have hstep : ∀ pl ∈ pls, ∀ sl, P sl → P (okSlots sl pl) := by
    intro pl hplm sl ⟨hl, ha⟩
    unfold okSlots
    split
    · rename_i hpk
      obtain ⟨r0, hr0, hm0, hseq, hnx, -, -, hlast⟩ := hi.seq_prompt hplm hpk.1
      have hlen : pl.start + pl.k = pl.seq.length := by rw [hnx, hseq, hlast hpk.2]
      split
      · refine ⟨fun s => ?_, fun r hr hrf => ?_⟩
        · rw [entry_commit]
          split
          · rename_i hj
            obtain ⟨rfl, -⟩ := hj
            have := ho2 pl hplm
            rw [hlen] at this
            simpa [limit] using this
          · exact hl s
        · rw [entry_commit]
          split
          · rename_i hj
            have : r0 = r := map_nodup_inj Req.slot _ hi.slots r0 r hr0 hr (by rw [← hm0.slot, hj.1])
            subst this
            exact ⟨by simp [limit, hseq], by simp [Agree, limit, hseq]⟩
          · exact ha r hr hrf
      · refine ⟨hl.invalidate _, fun r hr hrf => ?_⟩
        rw [entry_invalidate]
        split
        · exact AgreeP.zero _ (by simp [limit])
        · exact ha r hr hrf
    · exact ⟨hl, ha⟩
  have hP := foldl_inv okSlots P pls h1.slots hP0 hstep
  rw [hs]
  refine ⟨hp, ?_, ?_, ?_, ?_⟩
  · show LedgerOk (copies cfg.B d2 sts).kv _
    rw [hkv]; exact hP.1
  · intro r hr' hrf
    show ReqOk (copies cfg.B d2 sts).kv _ r
    rw [hkv]
    simp only at hr'
    rw [hr] at hr'
    by_cases he : ∃ pl ∈ pls, pl.id = r.id
    · obtain ⟨pl, hm, he⟩ := he
      have m := hi.plan_of hr' hm he
      refine ⟨?_, hP.2 r hr' hrf, m.gen⟩
      have := ho2 pl hm
      rw [m.slot, m.seq, m.next] at this
      exact this
    · obtain ⟨hok, hsl⟩ := hi.noplan hr' hrf (fun pl hm h => he ⟨pl, hm, h⟩)
      refine ⟨?_, hP.2 r hr' hrf, hok.gen⟩
      intro j hj
      rw [hfr r.slot hsl]
      exact hok.own j hj
  · show (h2.reqs.map Req.id).Nodup
    rw [hr]; exact hi.ids
  · show (h2.reqs.map Req.slot ++ h2.free).Nodup
    rw [hr, hf, keys_slots hi.keys, hi.free]; exact hsl0

theorem good_fail (cfg : Config) {σ : State} {h1 h2 : Host} {pls : List Plan} {seen : List Nat}
    (hi : PlanInv cfg.B σ.dev (σ.host.reqs.map Req.key) σ.host.free seen h1 pls)
    (hs : h2.slots = h1.slots) (hr : h2.reqs = h1.reqs) (hf : h2.free = h1.free)
    (hsl0 : (σ.host.reqs.map Req.slot ++ σ.host.free).Nodup) {d' : Dev} (hp : h2.pool.Inv cfg.B d')
    (hkv : ∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → d'.kv s = σ.dev.kv s) :
    Good cfg.B { host := pls.foldl failOne h2, dev := d' } := by
  have hn2 : (h2.reqs.map Req.id).Nodup := by rw [hr]; exact hi.ids
  have hex : ∀ pl ∈ pls, ∃ r ∈ h2.reqs, r.id = pl.id := by
    intro pl hpl
    obtain ⟨r, hr', hm⟩ := hi.accMatch pl hpl
    exact ⟨r, hr ▸ hr', hm.id.symm⟩
  obtain ⟨f1, f2, f3, f4, f5, f6⟩ := failFold_spec pls h2 hn2 hex
  refine ⟨by simp only; rw [f1]; exact hp, ?_, ?_, ?_, ?_⟩
  · intro s j hj
    simp only at hj ⊢
    by_cases he : ∃ pl ∈ pls, pl.slot = s
    · rw [f5 s he] at hj; omega
    · have hall : ∀ pl ∈ pls, pl.slot ≠ s := fun pl hpl h => he ⟨pl, hpl, h⟩
      rw [f6 s hall, hs] at hj ⊢
      rw [hkv s hall]
      exact hi.ledger s j hj
  · intro r hr' hrf
    simp only at hr' ⊢
    obtain ⟨hr2, hne⟩ := f4 r hr' hrf
    rw [hr] at hr2
    obtain ⟨hok, hsl⟩ := hi.noplan hr2 hrf (fun pl hpl h => hne pl hpl h.symm)
    have he : (pls.foldl failOne h2).slots.entry r.slot = h1.slots.entry r.slot := by rw [f6 _ hsl, hs]
    refine ⟨?_, by rw [he]; exact hok.agree, hok.gen⟩
    intro j hj
    rw [hkv _ hsl]; exact hok.own j hj
  · show ((pls.foldl failOne h2).reqs.map Req.id).Nodup
    rw [keys_ids f3]; exact hn2
  · show ((pls.foldl failOne h2).reqs.map Req.slot ++ (pls.foldl failOne h2).free).Nodup
    rw [keys_slots f3, f2, hr, hf, keys_slots hi.keys, hi.free]; exact hsl0

theorem compute_pool : ∀ (pls : List Plan) (d : Dev), (compute d pls).pkv = d.pkv ∧ (compute d pls).pctx = d.pctx := by
  intro pls
  induction pls with
  | nil => intro d; exact ⟨rfl, rfl⟩
  | cons pl pls ih => intro d; exact ih (compute1 d pl)

theorem step_pool (B : Nat) (d : Dev) (pls : List Plan) :
    (compute (restores B d pls) pls).pkv = d.pkv ∧ (compute (restores B d pls) pls).pctx = d.pctx := by
  obtain ⟨c1, c2⟩ := compute_pool pls (restores B d pls)
  obtain ⟨r1, r2, -⟩ := restores_frame B pls d
  exact ⟨c1.trans r1, c2.trans r2⟩

/-- A configuration is honest when it has neither planted reuse (`trust`)
nor the unreset failed flush (`flushReset`). -/
def Config.Honest (cfg : Config) : Prop := cfg.trust = false ∧ cfg.flushReset = true

theorem Good.stepEv (cfg : Config) (hc : cfg.Honest) {σ : State} (hg : Good cfg.B σ)
    (parts : List Part) (out : Outcome) (junk : Rows) :
    Good cfg.B (σ.step cfg (.step parts out junk)) := by
  obtain ⟨seen, hi⟩ := hg.plan cfg hc.1 parts
  simp only [State.step, Host.stepParts]
  generalize σ.host.plan cfg parts = P at hi ⊢
  obtain ⟨h1, pls⟩ := P
  simp only at hi ⊢
  obtain ⟨p1, p2⟩ := step_pool cfg.B σ.dev pls
  have hst := stores_spec cfg pls h1 (compute (restores cfg.B σ.dev pls) pls) (hi.pool.congr p1 p2) hi.storeOk
  generalize h1.stores cfg pls = S at hst ⊢
  obtain ⟨h2, sts⟩ := S
  simp only at hst ⊢
  obtain ⟨s1, s2, s3, s4⟩ := hst
  have hfr2 := hi.frame2
  -- a failure leaves the pool reset, or no stores and the pool as planned
  have hfail : ∀ (pending : Bool) (d' : Dev),
      (sts = [] → pending = true → d'.pkv = σ.dev.pkv ∧ d'.pctx = σ.dev.pctx) →
      (∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → d'.kv s = σ.dev.kv s) →
      (pending = false → d' = copies cfg.B (compute (restores cfg.B σ.dev pls) pls) sts) →
      Good cfg.B { host := pls.foldl failOne (failStart pending sts h2), dev := d' } := by
    intro pending d' hpk hkv hd
    unfold failStart
    split
    · exact good_fail (h2 := { h2 with pool := h2.pool.reset, ctr := {} }) cfg hi s1 s2 s3 hg.slots
        (Pool.Inv.reset _ _ _) hkv
    · rename_i hc'
      cases pending with
      | false => exact good_fail cfg hi s1 s2 s3 hg.slots (hd rfl ▸ s4) hkv
      | true =>
        have : sts = [] := by simpa using hc'
        subst this
        obtain ⟨k1, k2⟩ := hpk rfl rfl
        exact good_fail cfg hi s1 s2 s3 hg.slots (s4.congr (k1.trans p1.symm) (k2.trans p2.symm)) hkv
  have hjs : ∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → (junkSlots σ.dev pls junk).kv s = σ.dev.kv s := by
    intro s hs
    funext j
    simp only [junkSlots]
    rw [ite_eq_right_iff.mpr (fun h => absurd h ?_)]
    simp only [List.any_eq_true, decide_eq_true_eq, not_exists, not_and]
    exact hs
  cases out with
  | ok =>
    rw [finish_ok]
    exact good_ok cfg hi s1 s2 s3 s4 hg.slots
  | failRestore =>
    rw [finish_fail _ _ _ _ _ (by simp)]
    simp only [devStep]
    exact hfail true _ (fun _ _ => ⟨rfl, rfl⟩) hjs (by simp)
  | failCompute =>
    rw [finish_fail _ _ _ _ _ (by simp)]
    simp only [devStep]
    exact hfail true _ (fun _ _ => ⟨rfl, rfl⟩) hjs (by simp)
  | failStore =>
    rw [finish_fail _ _ _ _ _ (by simp)]
    simp only [pendingOf, hc.2, devStep]
    refine hfail true _ (fun he _ => ⟨?_, p2⟩) (fun s hs => hfr2 s hs) (by simp)
    subst he
    funext p o
    simp [junkPool, p1]
  | failAfter =>
    rw [finish_fail _ _ _ _ _ (by simp)]
    simp only [devStep]
    exact hfail false _ (fun _ h => by simp at h) (fun s hs => by rw [copies_kv]; exact hfr2 s hs) (fun _ => rfl)

end PrefixIsolation
