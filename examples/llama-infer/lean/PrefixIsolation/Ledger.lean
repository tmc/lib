import PrefixIsolation.Pool

/-!
# Ledger

The slot ledger's invariant: rows `[0, limit)` of each slot were computed
from the ledger's tokens, where `limit` is `min validLen len(tokens)` as
serveSlotKV.prefix reads it.
-/

namespace PrefixIsolation

def limit (e : SlotEntry) : Nat := min e.validLen e.tokens.length

/-- `LedgerOk kv sl`: every slot's ledger describes its rows. -/
def LedgerOk (kv : Rows) (sl : Slots) : Prop := ∀ s, own kv s (sl.entry s).tokens (limit (sl.entry s))

/-- `Agree e seq`: the ledger's tokens agree with `seq` as far as it claims. -/
def Agree (e : SlotEntry) (seq : List Tok) : Prop := e.tokens.take (limit e) = seq.take (limit e)

theorem lcp_spec : ∀ (n : Nat) (a b : List Tok),
    lcp n a b ≤ n ∧ lcp n a b ≤ a.length ∧ a.take (lcp n a b) = b.take (lcp n a b) := by
  intro n
  induction n with
  | zero => intro a b; simp [lcp]
  | succ n ih =>
    intro a b
    cases a with
    | nil => simp [lcp]
    | cons x xs =>
      cases b with
      | nil => simp [lcp]
      | cons y ys =>
        simp only [lcp]
        split
        · rename_i hxy
          subst hxy
          obtain ⟨h1, h2, h3⟩ := ih xs ys
          refine ⟨by omega, by simp; omega, ?_⟩
          simp [List.take_succ_cons, h3]
        · simp

/-- The honest slot match reuses only tokens the ledger shares with the
prompt, and fewer than the prompt has. -/
theorem prefixLen_spec (B : Nat) (e : SlotEntry) (prompt : List Tok) :
    prefixLen B e prompt false ≤ limit e ∧
    e.tokens.take (prefixLen B e prompt false) = prompt.take (prefixLen B e prompt false) ∧
    (prompt ≠ [] → prefixLen B e prompt false < prompt.length) := by
  have hb := lcp_spec (min (limit e) prompt.length) e.tokens prompt
  unfold prefixLen
  simp only [Bool.false_eq_true, ite_false]
  by_cases hB : prompt.length ≤ B
  · simp only [hB, ite_true]
    refine ⟨Nat.zero_le _, by simp, fun hne => ?_⟩
    cases prompt with
    | nil => simp at hne
    | cons _ _ => simp
  · simp only [hB, ite_false]
    by_cases hz : min e.validLen e.tokens.length = 0
    · simp only [hz, ite_true]
      refine ⟨Nat.zero_le _, by simp, fun hne => ?_⟩
      cases prompt with
      | nil => simp at hne
      | cons _ _ => simp
    · simp only [hz, ite_false]
      obtain ⟨h1, h2, h3⟩ := hb
      unfold limit at h1 h2 h3
      generalize lcp (min (min e.validLen e.tokens.length) prompt.length) e.tokens prompt = l at h1 h2 h3 ⊢
      generalize hl' : (if prompt.length ≤ l then prompt.length - 1 else l) = l'
      have hl'l : l' ≤ l := by subst hl'; split <;> omega
      have hl'p : l' < prompt.length := by subst hl'; split <;> omega
      have hm : l' / B * B ≤ l' := Nat.div_mul_le_self l' B
      refine ⟨by unfold limit; omega, ?_, fun _ => by omega⟩
      have := congrArg (List.take (l' / B * B)) h3
      simpa [List.take_take, Nat.min_eq_left (Nat.le_trans hm hl'l)] using this

theorem getD_set (l : List SlotEntry) (i j : Nat) (x : SlotEntry) :
    (l.set i x).getD j {} = if i = j ∧ i < l.length then x else l.getD j {} := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_set]
  by_cases hij : i = j
  · subst hij
    by_cases hi : i < l.length
    · simp [hi]
    · simp [hi]
  · simp [hij]

theorem entry_none (s : Slots) (i : Nat) (h : ¬i < s.slots.length) : s.entry i = {} := by
  simp [Slots.entry, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt h)]

theorem entry_invalidate (s : Slots) (i j : Nat) :
    (s.invalidate i).entry j = if i = j ∧ i < s.slots.length then { s.entry i with validLen := 0, tokens := [] } else s.entry j := by
  simp only [Slots.invalidate, Slots.entry, getD_set]

theorem limit_invalidate (s : Slots) (i : Nat) : limit ((s.invalidate i).entry i) = 0 := by
  rw [entry_invalidate]; split
  · simp [limit]
  · rename_i h
    rw [entry_none s i (by omega)]; simp [limit]

theorem LedgerOk.invalidate {kv : Rows} {s : Slots} (h : LedgerOk kv s) (i : Nat) :
    LedgerOk kv (s.invalidate i) := by
  intro j
  rw [entry_invalidate]
  split
  · simp [own, limit]
  · exact h j

theorem LedgerOk.reset {kv : Rows} (s : Slots) : LedgerOk kv s.reset := by
  intro j
  simp only [Slots.reset, Slots.entry, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases s.slots[j]? <;> simp [own, limit]

theorem Agree.zero {e : SlotEntry} (seq : List Tok) (h : limit e = 0) : Agree e seq := by
  simp [Agree, h]

theorem Agree.reset (s : Slots) (j : Nat) (seq : List Tok) : Agree (s.reset.entry j) seq := by
  apply Agree.zero
  simp only [Slots.reset, Slots.entry, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases s.slots[j]? <;> simp [limit]

theorem entry_onAcquire (s : Slots) (i j m : Nat) :
    (s.onAcquire i m).entry j =
      if i = j ∧ i < s.slots.length then
        { (if m = 0 then { s.entry i with validLen := 0, tokens := [] }
            else if m < (s.entry i).validLen then { s.entry i with validLen := m, tokens := (s.entry i).tokens.take m }
            else s.entry i) with lastUsed := s.clock + 1 }
      else s.entry j := by
  unfold Slots.onAcquire
  split
  · simp only [Slots.entry, getD_set]
  · rename_i h; simp only [show ¬(i = j ∧ i < s.slots.length) from fun h' => h h'.2, ite_false]

/-- onAcquire keeps the ledger true, whatever it is told was matched. -/
theorem LedgerOk.onAcquire {kv : Rows} {s : Slots} (h : LedgerOk kv s) (i m : Nat) :
    LedgerOk kv (s.onAcquire i m) := by
  intro j
  rw [entry_onAcquire]
  split
  · rename_i hij
    obtain ⟨rfl, -⟩ := hij
    have hj := h i
    split
    · simp [own, limit]
    · split
      · rename_i _ hm
        intro x hx
        simp only [limit, List.length_take] at hx
        simp only
        rw [List.take_take, Nat.min_eq_left (by omega)]
        exact hj x (by unfold limit; omega)
      · exact hj
  · exact h j

/-- After an honest admission the slot's ledger agrees with the prompt. -/
theorem Agree.onAcquire {s : Slots} {i m : Nat} {prompt : List Tok}
    (ht : (s.entry i).tokens.take m = prompt.take m) :
    Agree ((s.onAcquire i m).entry i) prompt := by
  rw [entry_onAcquire]
  split
  · split
    · simp [Agree, limit]
    · split
      · rename_i _ hlt
        simp only [Agree, limit, List.length_take]
        have hmin : min m (min m (s.entry i).tokens.length) ≤ m := by omega
        rw [List.take_take, Nat.min_eq_left hmin, ← Nat.min_eq_left hmin, ← List.take_take, ht,
          List.take_take]
      · rename_i _ hge
        simp only [Agree]
        change List.take (limit (s.entry i)) _ = List.take (limit (s.entry i)) _
        have hle : limit (s.entry i) ≤ m := by unfold limit; omega
        rw [← Nat.min_eq_left hle, ← List.take_take, ht, List.take_take, Nat.min_eq_left hle]
  · rename_i hi
    rw [entry_none s i (by omega)]
    simp [Agree, limit]

theorem entry_onAcquire_ne (s : Slots) (i j m : Nat) (h : i ≠ j) : (s.onAcquire i m).entry j = s.entry j := by
  rw [entry_onAcquire]; simp [h]

theorem entry_commit (s : Slots) (i j : Nat) (prompt : List Tok) :
    (s.commit i prompt).entry j =
      if i = j ∧ i < s.slots.length then { tokens := prompt, validLen := prompt.length, lastUsed := s.clock + 1 }
      else s.entry j := by
  unfold Slots.commit
  split
  · simp only [Slots.entry, getD_set]
  · rename_i hi; simp only [show ¬(i = j ∧ i < s.slots.length) from fun h' => hi h'.2, ite_false]

end PrefixIsolation
