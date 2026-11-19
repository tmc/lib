import PrefixIsolation.Device

/-!
# Prepare

preparePromptPrefixLocked, honest: the rows a prompt starts from, in
place or restored, were computed from the prompt.
-/

namespace PrefixIsolation

/-- `AgreeP e prompt`: the ledger claims at most the prompt, and agrees with it. -/
def AgreeP (e : SlotEntry) (prompt : List Tok) : Prop := limit e ≤ prompt.length ∧ Agree e prompt

theorem AgreeP.zero {e : SlotEntry} (prompt : List Tok) (h : limit e = 0) : AgreeP e prompt :=
  ⟨by omega, Agree.zero prompt h⟩

/-- `ReqOk kv sl r`: request `r`'s rows `[0, next)` are its own, and its
slot's ledger agrees with its prompt. -/
structure ReqOk (kv : Rows) (sl : Slots) (r : Req) : Prop where
  own : own kv r.slot r.seq r.next
  agree : AgreeP (sl.entry r.slot) r.prompt
  gen : r.gen = [] ∨ r.prompt.length ≤ r.next

/-- Rows the ledger claims, read as rows of a sequence extending the prompt. -/
theorem AgreeP.row {e : SlotEntry} {prompt gen : List Tok} (h : AgreeP e prompt) {j : Nat}
    (hj : j < limit e) : e.tokens.take (j + 1) = (prompt ++ gen).take (j + 1) := by
  obtain ⟨hl, ha⟩ := h
  rw [List.take_append_of_le_length (by omega)]
  have := congrArg (List.take (j + 1)) ha
  simpa [List.take_take, Nat.min_eq_left (show j + 1 ≤ limit e by omega)] using this

theorem observe_spec (cfg : Config) {d : Dev} {p : Pool} (c : Counters) (toks : List Tok)
    (hashes : List Nat) (sc : Nat) (hi : p.Inv cfg.B d) :
    (observe cfg p c toks hashes sc).1.Inv cfg.B d ∧
    (((observe cfg p c toks hashes sc).2.2.usePool = false ∧
        (observe cfg p c toks hashes sc).2.2.cached = (if toks = [] then 0 else sc)) ∨
     ((observe cfg p c toks hashes sc).2.2.usePool = true ∧ toks ≠ [] ∧
        (observe cfg p c toks hashes sc).2.2.cached = (observe cfg p c toks hashes sc).2.2.blocks.length * cfg.B ∧
        (observe cfg p c toks hashes sc).2.2.cached < toks.length ∧
        ∀ k (hk : k < (observe cfg p c toks hashes sc).2.2.blocks.length), ∀ o, o < cfg.B →
          d.pkv ((observe cfg p c toks hashes sc).2.2.blocks[k]) o = .row (toks.take (k * cfg.B + o + 1)))) := by
  unfold observe
  by_cases he : toks.isEmpty
  · simp only [he, ite_true]
    refine ⟨hi, Or.inl ?_⟩
    simp [List.isEmpty_iff.mp he]
  · simp only [he, Bool.false_eq_true, ite_false]
    have hne : toks ≠ [] := by simpa using he
    obtain ⟨m1, m2, m3⟩ := matchPrompt_spec (B := cfg.B) (toks := toks) hashes hi
    generalize matchPrompt cfg.B p toks hashes = mp at m1 m2 m3
    obtain ⟨p', blocks⟩ := mp
    simp only at m1 m2 m3 ⊢
    by_cases hc : sc < blocks.length * cfg.B ∧ (!blocks.isEmpty) = true
    · simp only [hc, and_self, ite_true]
      refine ⟨m1, Or.inr ⟨?_, hne, ?_, ?_, ?_⟩⟩ <;> simp_all
    · simp only [hc, ite_false]
      refine ⟨m1, Or.inl ⟨?_, ?_⟩⟩ <;> simp_all

theorem own_zero (kv : Rows) (s : Nat) (seq : List Tok) : own kv s seq 0 := fun _ h => absurd h (Nat.not_lt_zero _)

/-- What prepare leaves: the rows `[0, next)` its restores leave in the slot
are the prompt's, and only the request's own slot entry changed. -/
structure PrepOk (B : Nat) (d : Dev) (h h' : Host) (r r' : Req) (rs : List (Nat × Nat)) : Prop where
  pool : h'.pool.Inv B d
  ledger : LedgerOk d.kv h'.slots
  reqs : h'.reqs = h.reqs
  free : h'.free = h.free
  frame : ∀ s, s ≠ r.slot → h'.slots.entry s = h.slots.entry s
  id : r'.id = r.id
  slot : r'.slot = r.slot
  prompt : r'.prompt = r.prompt
  gen : r'.gen = r.gen
  failed : r'.failed = r.failed
  checked : r'.checked = true
  own : own (rs.foldl (fun d bp => restore1 B d r.slot bp.1 bp.2) d).kv r.slot r.prompt r'.next
  lt : r'.next < r.prompt.length
  agree : AgreeP (h'.slots.entry r.slot) r.prompt
  restores : rs = [] ∨ limit (h'.slots.entry r.slot) = 0

theorem entry_invalidate_ne (sl : Slots) (i j : Nat) (h : j ≠ i) : (sl.invalidate i).entry j = sl.entry j := by
  rw [entry_invalidate]; simp [Ne.symm h]

theorem prepare_spec (cfg : Config) (ht : cfg.trust = false) {d : Dev} {h : Host} {r : Req}
    (enabled : Bool) (hp : h.pool.Inv cfg.B d) (hl : LedgerOk d.kv h.slots)
    (hr : ReqOk d.kv h.slots r) (hn : r.next < r.prompt.length) :
    PrepOk cfg.B d h (h.prepare cfg r enabled).1 r (h.prepare cfg r enabled).2.1
      (h.prepare cfg r enabled).2.2.2 := by
  have hg : r.gen = [] := by rcases hr.gen with h | h; exact h; omega
  have hseq : r.seq = r.prompt := by simp [Req.seq, hg]
  have hown : own d.kv r.slot r.prompt r.next := hseq ▸ hr.own
  -- the invalidating branches
  have inval : ∀ (h' : Host) (r' : Req), h'.pool.Inv cfg.B d → h'.reqs = h.reqs → h'.free = h.free →
      h'.slots = h.slots.invalidate r.slot → r'.id = r.id → r'.slot = r.slot → r'.prompt = r.prompt →
      r'.gen = r.gen → r'.failed = r.failed → r'.checked = true → r'.next = r.next →
      PrepOk cfg.B d h h' r r' [] := by
    intro h' r' p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11
    refine ⟨p1, p4 ▸ hl.invalidate _, p2, p3, fun s hs => by rw [p4, entry_invalidate_ne _ _ _ hs],
      p5, p6, p7, p8, p9, p10, by rw [p11]; exact hown, by omega, ?_, Or.inl rfl⟩
    rw [p4]; exact AgreeP.zero _ (limit_invalidate _ _)
  unfold Host.prepare
  by_cases he : enabled = false
  · subst he
    exact inval _ _ hp rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
  · simp only [he, Bool.not_true, Bool.false_eq_true, ite_false]
    rw [ht]
    have hpl := prefixLen_spec cfg.B (h.slots.entry r.slot) r.prompt
    generalize hsc : min r.slotMatched (prefixLen cfg.B (h.slots.entry r.slot) r.prompt false) = sc
    obtain ⟨o1, o2⟩ := observe_spec cfg h.ctr r.prompt r.hashes sc hp
    generalize observe cfg h.pool h.ctr r.prompt r.hashes sc = ob at o1 o2
    obtain ⟨pool, ctr, pr⟩ := ob
    simp only at o1 o2 ⊢
    by_cases hc0 : pr.cached = 0
    · simp only [hc0, ite_true]
      exact inval _ _ o1 rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
    · simp only [hc0, ite_false]
      have hne : r.prompt ≠ [] := by intro h; simp [h] at hn
      rcases o2 with ⟨hu, hcs⟩ | ⟨hu, -, hcb, hclt, hrows⟩
      · simp only [hu, Bool.not_false, ite_true]
        simp only [hne, ite_false] at hcs
        have h1 : sc ≤ prefixLen cfg.B (h.slots.entry r.slot) r.prompt false := by omega
        refine ⟨o1, hl, rfl, rfl, fun _ _ => rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_, hr.agree,
          Or.inl rfl⟩
        · intro j hj
          simp only [List.foldl_nil] at hj ⊢
          rw [hcs] at hj
          have hj' : j < limit (h.slots.entry r.slot) := by omega
          rw [hl r.slot j hj']
          have := congrArg (List.take (j + 1)) hpl.2.1
          simpa [List.take_take, Nat.min_eq_left (show j + 1 ≤ prefixLen cfg.B (h.slots.entry r.slot) r.prompt false by omega)] using this
        · have := hpl.2.2 hne; simp only; omega
      · simp only [hu, Bool.not_true, Bool.false_eq_true, ite_false]
        refine ⟨o1, hl.invalidate _, rfl, rfl, fun s hs => entry_invalidate_ne _ _ _ hs, rfl, rfl, rfl,
          rfl, rfl, rfl, ?_, by simp only; omega, AgreeP.zero _ (limit_invalidate _ _),
          Or.inr (limit_invalidate _ _)⟩
        simp only
        rw [hcb]
        have := restore_pairs_own (B := cfg.B) (s := r.slot) (toks := r.prompt) pr.blocks 0 d
          (fun k hk o ho => by simpa using hrows k hk o ho) (by intro j hj; simp at hj)
        simpa using this

end PrefixIsolation
