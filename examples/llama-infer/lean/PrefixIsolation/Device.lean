import PrefixIsolation.Ledger

/-!
# Device

The device side of a step is slot-local: a restore or a prefill chunk
writes only its own slot, and reads only its own slot and the pool.
-/

namespace PrefixIsolation

theorem map_nodup_inj {α β : Type} (f : α → β) :
    ∀ (l : List α), (l.map f).Nodup → ∀ a b, a ∈ l → b ∈ l → f a = f b → a = b := by
  intro l
  induction l with
  | nil => intro _ a b ha; simp at ha
  | cons x xs ih =>
    intro hn a b ha hb hab
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hn
    simp only [List.mem_cons] at ha hb
    rcases ha with rfl | ha <;> rcases hb with rfl | hb
    · rfl
    · exact absurd ⟨b, hb, hab.symm⟩ hn.1
    · exact absurd ⟨a, ha, hab⟩ hn.1
    · exact ih hn.2 a b ha hb hab

/-- `restoreOne B d pl` applies the plan's own restores. -/
def restoreOne (B : Nat) (d : Dev) (pl : Plan) : Dev :=
  pl.restores.foldl (fun d bp => restore1 B d pl.slot bp.1 bp.2) d

theorem restores_cons (B : Nat) (d : Dev) (pl : Plan) (pls : List Plan) :
    restores B d (pl :: pls) = restores B (restoreOne B d pl) pls := rfl

theorem restores_append (B : Nat) (d : Dev) (a b : List Plan) :
    restores B d (a ++ b) = restores B (restores B d a) b := by
  simp [restores, List.foldl_append]

theorem restore_fold_frame (B s : Nat) :
    ∀ (rs : List (Nat × Nat)) (d : Dev),
      (rs.foldl (fun d bp => restore1 B d s bp.1 bp.2) d).pkv = d.pkv ∧
      (rs.foldl (fun d bp => restore1 B d s bp.1 bp.2) d).pctx = d.pctx ∧
      ∀ s', s' ≠ s → (rs.foldl (fun d bp => restore1 B d s bp.1 bp.2) d).kv s' = d.kv s' := by
  intro rs
  induction rs with
  | nil => intro d; exact ⟨rfl, rfl, fun _ _ => rfl⟩
  | cons bp rs ih =>
    intro d
    obtain ⟨h1, h2, h3⟩ := ih (restore1 B d s bp.1 bp.2)
    refine ⟨h1, h2, fun s' hs => ?_⟩
    simp only [List.foldl_cons]
    rw [h3 s' hs]
    simp [restore1, hs]

/-- A slot's rows after its restores depend only on its rows before and the pool. -/
theorem restore_fold_congr (B s : Nat) :
    ∀ (rs : List (Nat × Nat)) (d d' : Dev), d.kv s = d'.kv s → d.pkv = d'.pkv →
      (rs.foldl (fun d bp => restore1 B d s bp.1 bp.2) d).kv s =
        (rs.foldl (fun d bp => restore1 B d s bp.1 bp.2) d').kv s := by
  intro rs
  induction rs with
  | nil => intro d d' h _; exact h
  | cons bp rs ih =>
    intro d d' h hp
    apply ih
    · funext j; simp only [restore1, true_and]; rw [hp, h]
    · simp [restore1, hp]

/-- `pairs b ps` restores rows `[b*B, (b + len ps)*B)` from blocks computed from `toks`. -/
theorem restore_pairs_own {B s : Nat} {toks : List Tok} :
    ∀ (ps : List Nat) (b : Nat) (d : Dev),
      (∀ k (hk : k < ps.length), ∀ o, o < B → d.pkv ps[k] o = .row (toks.take ((b + k) * B + o + 1))) →
      own d.kv s toks (b * B) →
      own ((pairs b ps).foldl (fun d bp => restore1 B d s bp.1 bp.2) d).kv s toks ((b + ps.length) * B) := by
  intro ps
  induction ps with
  | nil => intro b d _ h; simpa [pairs] using h
  | cons p ps ih =>
    intro b d hk hown
    simp only [pairs, List.foldl_cons]
    have hk' : ∀ k (hk2 : k < ps.length), ∀ o, o < B →
        (restore1 B d s b p).pkv ps[k] o = .row (toks.take ((b + 1 + k) * B + o + 1)) := by
      intro k hk2 o ho
      have := hk (k + 1) (by simp; omega) o ho
      simp only [List.getElem_cons_succ] at this
      simp only [restore1]
      rw [this, show b + (k + 1) = b + 1 + k by omega]
    have hown' : own (restore1 B d s b p).kv s toks ((b + 1) * B) := by
      intro j hj
      simp only [restore1, true_and]
      rw [Nat.succ_mul] at hj
      split
      · rename_i hjb
        have := hk 0 (by simp) (j - b * B) (by omega)
        simp only [List.getElem_cons_zero, Nat.add_zero] at this
        rw [this, show b * B + (j - b * B) = j by omega]
      · exact hown j (by omega)
    have := ih (b + 1) _ hk' hown'
    simpa [Nat.add_assoc, Nat.add_comm 1] using this

theorem restores_frame (B : Nat) :
    ∀ (pls : List Plan) (d : Dev),
      (restores B d pls).pkv = d.pkv ∧ (restores B d pls).pctx = d.pctx ∧
      ∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → (restores B d pls).kv s = d.kv s := by
  intro pls
  induction pls with
  | nil => intro d; exact ⟨rfl, rfl, fun _ _ => rfl⟩
  | cons pl pls ih =>
    intro d
    rw [restores_cons]
    obtain ⟨f1, f2, f3⟩ := restore_fold_frame B pl.slot pl.restores d
    obtain ⟨h1, h2, h3⟩ := ih (restoreOne B d pl)
    refine ⟨h1.trans f1, h2.trans f2, fun s hs => ?_⟩
    rw [h3 s (fun q hq => hs q (List.mem_cons_of_mem _ hq))]
    exact f3 s (fun h => hs pl (List.mem_cons_self) h.symm)

/-- With distinct slots, a plan's slot after all the step's restores is its
slot after its own. -/
theorem restores_slot (B : Nat) (pls : List Plan) (hn : (pls.map Plan.slot).Nodup) (d : Dev)
    (pl : Plan) (hpl : pl ∈ pls) :
    (restores B d pls).kv pl.slot = (restoreOne B d pl).kv pl.slot := by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem hpl
  have hd : ∀ q ∈ a ++ b, q.slot ≠ pl.slot := by
    intro q hq heq
    have := map_nodup_inj Plan.slot _ hn q pl
      (by rcases List.mem_append.mp hq with h | h <;> simp [h]) (by simp) heq
    subst this
    simp only [List.map_append, List.map_cons] at hn
    have := (List.nodup_append.mp hn)
    simp at hq
    rcases hq with hq | hq
    · exact this.2.2 q.slot (List.mem_map_of_mem hq) q.slot (List.mem_cons_self) rfl
    · exact (List.nodup_cons.mp this.2.1).1 (List.mem_map_of_mem hq)
  rw [restores_append, restores_cons]
  obtain ⟨-, -, h3⟩ := restores_frame B b (restoreOne B (restores B d a) pl)
  rw [h3 pl.slot (fun q hq => hd q (by simp [hq]))]
  obtain ⟨p1, -, p3⟩ := restores_frame B a d
  exact restore_fold_congr B pl.slot pl.restores _ _ (p3 pl.slot (fun q hq => hd q (by simp [hq]))) p1

theorem compute1_frame (d : Dev) (pl : Plan) :
    (compute1 d pl).pkv = d.pkv ∧ (compute1 d pl).pctx = d.pctx ∧
    ∀ s, s ≠ pl.slot → (compute1 d pl).kv s = d.kv s := by
  refine ⟨rfl, rfl, fun s hs => ?_⟩
  simp [compute1, hs]

theorem compute1_own (d : Dev) (pl : Plan) (h : own d.kv pl.slot pl.seq pl.start) :
    own (compute1 d pl).kv pl.slot pl.seq (pl.start + pl.k) := by
  intro j hj
  simp only [compute1, true_and]
  split
  · simp [h]
  · exact h j (by omega)

/-- With distinct slots, computing the plans in order, each finds its rows
as they were before the step's computes. -/
theorem attends_of_own : ∀ (pls : List Plan) (d : Dev), (pls.map Plan.slot).Nodup →
    (∀ pl ∈ pls, own d.kv pl.slot pl.seq pl.start) → attends d pls := by
  intro pls
  induction pls with
  | nil => intro _ _ _; trivial
  | cons pl pls ih =>
    intro d hn h
    refine ⟨h pl List.mem_cons_self, ih _ (List.nodup_cons.mp hn).2 fun q hq j hj => ?_⟩
    have hne : q.slot ≠ pl.slot := by
      intro heq
      exact (List.nodup_cons.mp hn).1 (heq ▸ List.mem_map_of_mem hq)
    rw [(compute1_frame d pl).2.2 q.slot hne]
    exact h q (List.mem_cons_of_mem _ hq) j hj

/-- After the computes, each plan's slot holds its own rows through its end,
and slots without a plan are unchanged. -/
theorem compute_spec : ∀ (pls : List Plan) (d : Dev), (pls.map Plan.slot).Nodup →
    (∀ pl ∈ pls, own d.kv pl.slot pl.seq pl.start) →
    (compute d pls).pkv = d.pkv ∧ (compute d pls).pctx = d.pctx ∧
    (∀ pl ∈ pls, own (compute d pls).kv pl.slot pl.seq (pl.start + pl.k)) ∧
    (∀ s, (∀ pl ∈ pls, pl.slot ≠ s) → (compute d pls).kv s = d.kv s) ∧
    (∀ pl ∈ pls, ∀ j, ¬(pl.start ≤ j ∧ j < pl.start + pl.k) → (compute d pls).kv pl.slot j = d.kv pl.slot j) := by
  intro pls
  induction pls with
  | nil => intro d _ _; exact ⟨rfl, rfl, by simp, fun _ _ => rfl, by simp⟩
  | cons pl pls ih =>
    intro d hn h
    have hne : ∀ q ∈ pls, q.slot ≠ pl.slot := by
      intro q hq heq
      exact (List.nodup_cons.mp hn).1 (heq ▸ List.mem_map_of_mem hq)
    have h' : ∀ q ∈ pls, own (compute1 d pl).kv q.slot q.seq q.start := by
      intro q hq j hj
      rw [(compute1_frame d pl).2.2 q.slot (hne q hq)]
      exact h q (List.mem_cons_of_mem _ hq) j hj
    obtain ⟨i1, i2, i3, i4, i5⟩ := ih (compute1 d pl) (List.nodup_cons.mp hn).2 h'
    simp only [compute, List.foldl_cons] at i1 i2 i3 i4 i5 ⊢
    refine ⟨i1, i2, ?_, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · intro j hj
        rw [i4 q.slot (fun r hr => (hne r hr))]
        exact compute1_own d q (h q List.mem_cons_self) j hj
      · exact i3 q hq
    · intro s hs
      rw [i4 s (fun r hr => hs r (List.mem_cons_of_mem _ hr))]
      exact (compute1_frame d pl).2.2 s (fun h => hs pl List.mem_cons_self h.symm)
    · intro q hq j hj
      rcases List.mem_cons.mp hq with rfl | hq
      · rw [i4 q.slot (fun r hr => (hne r hr))]
        simp only [compute1, true_and]
        simp only [hj, ite_false]
      · rw [i5 q hq j hj, (compute1_frame d pl).2.2 q.slot (hne q hq)]

end PrefixIsolation
