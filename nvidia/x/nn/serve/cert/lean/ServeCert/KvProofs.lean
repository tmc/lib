import ServeCert.Kv

/-!
# Proofs about the BlockAllocator model
-/

namespace ServeCert.Kv

/-- Occurrences of block `b` across all sequence tables. -/
def occ (seqs : List Seq) (b : Nat) : Nat := (seqs.map fun q => q.table.count b).sum

/-- The conservation invariant: each block's holders are its table
occurrences plus its Retains; a block is free exactly when it has no holder;
each table covers its sequence's length. -/
structure Inv (s : St) : Prop where
  cons : ∀ b, b < s.total → s.holders b = (occ s.seqs b : Int) + (s.retained b : Int)
  freeIff : ∀ b, b < s.total → (b ∈ s.freeRev ↔ s.holders b = 0)
  nodup : s.freeRev.Nodup
  freeLt : ∀ b ∈ s.freeRev, b < s.total
  tblLt : ∀ q ∈ s.seqs, ∀ b ∈ q.table, b < s.total
  ids : (s.seqs.map (·.id)).Nodup
  bsPos : 0 < s.bs
  cap : ∀ q ∈ s.seqs, q.table.length = ceilDiv q.len s.bs

/-! ## Free-list bookkeeping -/

/-- The free-list half of the invariant, against an expected holder count `E`. -/
structure J (s : St) (E : Nat → Int) : Prop where
  hE : ∀ b, b < s.total → s.holders b = E b
  freeIff : ∀ b, b < s.total → (b ∈ s.freeRev ↔ s.holders b = 0)
  nodup : s.freeRev.Nodup
  freeLt : ∀ b ∈ s.freeRev, b < s.total

theorem J.congr {s : St} {E E' : Nat → Int} (h : J s E) (he : ∀ b, b < s.total → E b = E' b) :
    J s E' :=
  ⟨fun b hb => (h.hE b hb).trans (he b hb), h.freeIff, h.nodup, h.freeLt⟩

theorem J_drop {s : St} {E : Nat → Int} {b : Nat} (h : J s E) (hb : b < s.total) (h1 : 1 ≤ E b) :
    J (drop s b) (upd E b (E b - 1)) := by
  have hhb := h.hE b hb
  have hnf : b ∉ s.freeRev := fun hm => by have := (h.freeIff b hb).mp hm; omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x hx
    simp only [drop, upd]
    split <;> simp_all [h.hE x hx]
  · intro x hx
    simp only [drop, upd]
    by_cases hxb : x = b
    · subst hxb
      split <;> simp_all
    · simp only [hxb, ↓reduceIte]
      split <;> simp [hxb, h.freeIff x hx]
  · simp only [drop]
    split
    · exact List.nodup_cons.mpr ⟨hnf, h.nodup⟩
    · exact h.nodup
  · intro x hx
    simp only [drop] at hx ⊢
    split at hx
    · rcases List.mem_cons.mp hx with rfl | hx
      · exact hb
      · exact h.freeLt x hx
    · exact h.freeLt x hx

theorem J_incr {s : St} {E : Nat → Int} {b : Nat} (h : J s E) (hb : b < s.total) (h1 : 1 ≤ E b) :
    J (incr s b) (upd E b (E b + 1)) := by
  have hhb := h.hE b hb
  have hnf : b ∉ s.freeRev := fun hm => by have := (h.freeIff b hb).mp hm; omega
  refine ⟨?_, ?_, h.nodup, h.freeLt⟩
  · intro x hx
    simp only [incr, upd]
    split <;> simp_all [h.hE x hx]
  · intro x hx
    simp only [incr, upd]
    by_cases hxb : x = b
    · subst hxb; simp only [↓reduceIte]; constructor <;> intro hh
      · exact absurd hh hnf
      · omega
    · simp only [hxb, ↓reduceIte]; exact h.freeIff x hx

theorem J_take {s s' : St} {E : Nat → Int} {b : Nat} (h : J s E) (ht : take s = some (b, s')) :
    J s' (upd E b (E b + 1)) ∧ b < s.total ∧ E b = 0 ∧ s'.total = s.total ∧ s'.seqs = s.seqs ∧
      s'.retained = s.retained ∧ s'.bs = s.bs ∧ s'.freeRev.length + 1 = s.freeRev.length := by
  unfold take at ht
  split at ht
  · simp at ht
  rename_i b0 rest hfr
  simp only [Option.some.injEq, Prod.mk.injEq] at ht
  obtain ⟨h1, h2⟩ := ht
  subst b0 s'
  have hmem : b ∈ s.freeRev := by rw [hfr]; exact List.mem_cons_self ..
  have hb := h.freeLt b hmem
  have h0 := (h.freeIff b hb).mp hmem
  have hE0 : E b = 0 := by rw [← h.hE b hb, h0]
  have hnd := h.nodup
  rw [hfr] at hnd
  have hnr := (List.nodup_cons.mp hnd)
  refine ⟨⟨?_, ?_, hnr.2, ?_⟩, hb, hE0, rfl, rfl, rfl, rfl, by simp [hfr]⟩
  · intro x hx
    simp only [upd]
    split <;> simp_all [h.hE x hx]
  · intro x hx
    simp only [upd]
    by_cases hxb : x = b
    · subst hxb; simp only [↓reduceIte]
      constructor
      · intro hm; exact absurd hm hnr.1
      · intro hh; simp at hh
    · simp only [hxb, ↓reduceIte]
      have := h.freeIff x hx
      rw [hfr] at this
      simpa [hxb] using this
  · intro x hx
    exact h.freeLt x (by rw [hfr]; exact List.mem_cons_of_mem _ hx)

theorem J_takeN : ∀ (n : Nat) (s : St) (E : Nat → Int), J s E → n ≤ s.freeRev.length →
    J (takeN n s).1 (fun x => E x + (takeN n s).2.count x) ∧
    (∀ b ∈ (takeN n s).2, b < s.total) ∧
    (takeN n s).1.total = s.total ∧ (takeN n s).1.seqs = s.seqs ∧ (takeN n s).1.retained = s.retained ∧
    (takeN n s).1.bs = s.bs := by
  intro n
  induction n with
  | zero =>
    intro s E h _
    refine ⟨?_, by simp [takeN], rfl, rfl, rfl, rfl⟩
    simpa [takeN] using h
  | succ n ih =>
    intro s E h hn
    unfold takeN
    split
    · rename_i ht
      unfold take at ht; split at ht
      · rename_i hfr; rw [hfr] at hn; simp at hn
      · simp at ht
    · rename_i b s' ht
      obtain ⟨hJ, hb, hE0, htot, hseq, hret, hbs, hlen⟩ := J_take h ht
      obtain ⟨hJ', hlt, htot', hseq', hret', hbs'⟩ := ih s' _ hJ (by omega)
      refine ⟨?_, ?_, by simp [htot', htot], by simp [hseq', hseq], by simp [hret', hret],
        by simp [hbs', hbs]⟩
      · refine hJ'.congr ?_
        intro x _
        simp only [upd, List.count_cons]
        by_cases hxb : x = b
        · subst hxb; simp; omega
        · have : (b == x) = false := by simp; omega
          simp [hxb, this]
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact hb
        · rw [← htot]; exact hlt x hx


theorem J.of_fields {s s' : St} {E : Nat → Int} (h : J s E) (hh : s'.holders = s.holders)
    (hf : s'.freeRev = s.freeRev) (ht : s'.total = s.total) : J s' E := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [hh, hf, ht] <;> assumption

theorem J_foldl_drop (g : St → Nat → St)
    (hg : ∀ s b, (g s b).holders = (drop s b).holders ∧ (g s b).freeRev = (drop s b).freeRev ∧
      (g s b).total = s.total) :
    ∀ (L : List Nat) (s : St) (E : Nat → Int), J s E → (∀ b ∈ L, b < s.total) →
      (∀ b, (L.count b : Int) ≤ E b) →
      J (L.foldl g s) (fun b => E b - L.count b) ∧ (L.foldl g s).total = s.total := by
  intro L
  induction L with
  | nil => intro s E h _ _; exact ⟨h.congr (by simp), rfl⟩
  | cons a L ih =>
    intro s E h hlt hc
    have ha : 1 ≤ E a := by have := hc a; simp at this; omega
    have hJ := J_drop h (hlt a (List.mem_cons_self ..)) ha
    have hJ' : J (g s a) (upd E a (E a - 1)) :=
      hJ.of_fields (hg s a).1 (hg s a).2.1 ((hg s a).2.2.trans rfl)
    have htot : (g s a).total = s.total := (hg s a).2.2
    obtain ⟨r1, r2⟩ := ih (g s a) _ hJ' (fun b hb => htot ▸ hlt b (List.mem_cons_of_mem _ hb)) (by
      intro b
      have := hc b
      simp only [upd, List.count_cons] at this ⊢
      by_cases hb : b = a
      · subst hb; simp at this ⊢; omega
      · have : (a == b) = false := by simp; omega
        simp_all)
    refine ⟨?_, by simp only [List.foldl_cons]; rw [r2, htot]⟩
    simp only [List.foldl_cons]
    refine r1.congr ?_
    intro b _
    simp only [upd, List.count_cons]
    by_cases hb : b = a
    · subst hb; simp; omega
    · have : (a == b) = false := by simp; omega
      simp [hb, this]

theorem J_foldl_incr (g : St → Nat → St)
    (hg : ∀ s b, (g s b).holders = (incr s b).holders ∧ (g s b).freeRev = (incr s b).freeRev ∧
      (g s b).total = s.total) :
    ∀ (L : List Nat) (s : St) (E : Nat → Int), J s E → (∀ b ∈ L, b < s.total ∧ 1 ≤ E b) →
      J (L.foldl g s) (fun b => E b + L.count b) ∧ (L.foldl g s).total = s.total := by
  intro L
  induction L with
  | nil => intro s E h _; exact ⟨h.congr (by simp), rfl⟩
  | cons a L ih =>
    intro s E h hlt
    have ha := hlt a (List.mem_cons_self ..)
    have hJ := J_incr h ha.1 ha.2
    have hJ' : J (g s a) (upd E a (E a + 1)) :=
      hJ.of_fields (hg s a).1 (hg s a).2.1 ((hg s a).2.2.trans rfl)
    have htot : (g s a).total = s.total := (hg s a).2.2
    obtain ⟨r1, r2⟩ := ih (g s a) _ hJ' (by
      intro b hb
      have := hlt b (List.mem_cons_of_mem _ hb)
      refine ⟨htot ▸ this.1, ?_⟩
      simp only [upd]
      split <;> omega)
    refine ⟨?_, by simp only [List.foldl_cons]; rw [r2, htot]⟩
    simp only [List.foldl_cons]
    refine r1.congr ?_
    intro b _
    simp only [upd, List.count_cons]
    by_cases hb : b = a
    · subst hb; simp; omega
    · have : (a == b) = false := by simp; omega
      simp [hb, this]

theorem foldl_drop_fields : ∀ (L : List Nat) (s : St),
    (L.foldl drop s).seqs = s.seqs ∧ (L.foldl drop s).retained = s.retained ∧ (L.foldl drop s).bs = s.bs := by
  intro L; induction L with
  | nil => intro s; exact ⟨rfl, rfl, rfl⟩
  | cons a L ih => intro s; exact ih (drop s a)

theorem foldl_incr_fields : ∀ (L : List Nat) (s : St),
    (L.foldl incr s).seqs = s.seqs ∧ (L.foldl incr s).retained = s.retained ∧ (L.foldl incr s).bs = s.bs ∧
    (L.foldl incr s).freeRev = s.freeRev := by
  intro L; induction L with
  | nil => intro s; exact ⟨rfl, rfl, rfl, rfl⟩
  | cons a L ih => intro s; exact ih (incr s a)

theorem foldl_incrR_fields : ∀ (L : List Nat) (s : St),
    (L.foldl incrR s).seqs = s.seqs ∧ (L.foldl incrR s).bs = s.bs ∧
    ∀ b, (L.foldl incrR s).retained b = s.retained b + L.count b := by
  intro L; induction L with
  | nil => intro s; exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons a L ih =>
    intro s
    obtain ⟨h1, h2, h3⟩ := ih (incrR s a)
    refine ⟨h1, h2, fun b => ?_⟩
    rw [List.foldl_cons, h3]
    simp only [incrR, upd, List.count_cons]
    by_cases hb : b = a
    · subst hb; simp; omega
    · have : (a == b) = false := by simp; omega
      simp [hb, this]

theorem foldl_dropR_fields : ∀ (L : List Nat) (s : St), (∀ b, L.count b ≤ s.retained b) →
    (L.foldl dropR s).seqs = s.seqs ∧ (L.foldl dropR s).bs = s.bs ∧
    ∀ b, (L.foldl dropR s).retained b = s.retained b - L.count b := by
  intro L; induction L with
  | nil => intro s _; exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons a L ih =>
    intro s hc
    obtain ⟨h1, h2, h3⟩ := ih (dropR s a) (by
      intro b
      have := hc b
      simp only [dropR, upd, List.count_cons] at this ⊢
      by_cases hb : b = a
      · subst hb; simp at this ⊢; omega
      · have : (a == b) = false := by simp; omega
        simp_all)
    refine ⟨h1, h2, fun b => ?_⟩
    have := hc b
    rw [List.foldl_cons, h3]
    simp only [dropR, upd, List.count_cons] at this ⊢
    by_cases hb : b = a
    · subst hb; simp at this ⊢; omega
    · have : (a == b) = false := by simp; omega
      simp [hb, this]

theorem occ_append (l : List Seq) (q : Seq) (b : Nat) :
    occ (l ++ [q]) b = occ l b + q.table.count b := by
  simp [occ, List.sum_append]

theorem count_le_occ : ∀ (l : List Seq) (q : Seq) (b : Nat), q ∈ l → q.table.count b ≤ occ l b := by
  intro l; induction l with
  | nil => simp
  | cons r l ih =>
    intro q b hq
    simp only [occ, List.map_cons, List.sum_cons] at ih ⊢
    rcases List.mem_cons.mp hq with rfl | hq
    · omega
    · have := ih q b hq; omega

theorem setSeq_of_not_mem (id : Int) (f : Seq → Seq) :
    ∀ l : List Seq, id ∉ l.map (·.id) → setSeq id f l = l := by
  intro l; induction l with
  | nil => intro _; rfl
  | cons r l ih =>
    intro h
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [setSeq, List.map_cons] at ih ⊢
    rw [ih h.2]; simp [Ne.symm h.1]

theorem setSeq_ids (id : Int) (f : Seq → Seq) (hf : ∀ r, (f r).id = r.id) :
    ∀ l : List Seq, (setSeq id f l).map (·.id) = l.map (·.id) := by
  intro l; induction l with
  | nil => rfl
  | cons r l ih =>
    simp only [setSeq, List.map_cons, List.map_map] at ih ⊢
    rw [ih]; split <;> simp [hf]

theorem occ_setSeq (id : Int) (f : Seq → Seq) (X : List Nat) (hf : ∀ r, (f r).table = r.table ++ X)
    (b : Nat) : ∀ l : List Seq, (l.map (·.id)).Nodup → id ∈ l.map (·.id) →
    occ (setSeq id f l) b = occ l b + X.count b := by
  intro l; induction l with
  | nil => simp
  | cons r l ih =>
    intro hnd hm
    simp only [List.map_cons, List.nodup_cons, List.mem_cons] at hnd hm
    by_cases hr : r.id = id
    · have hn : id ∉ l.map (·.id) := hr ▸ hnd.1
      have := setSeq_of_not_mem id f l hn
      simp only [setSeq] at this
      simp only [occ, setSeq, List.map_cons, List.sum_cons, hr, ↓reduceIte, this, hf,
        List.count_append]
      omega
    · have hm' : id ∈ l.map (·.id) := by
        rcases hm with h | h
        · exact absurd h.symm hr
        · exact h
      have := ih hnd.2 hm'
      simp only [occ, setSeq, List.map_cons, List.sum_cons, hr, ↓reduceIte] at this ⊢
      omega

theorem setSeq_mem (id : Int) (f : Seq → Seq) (l : List Seq) (q : Seq) (hq : q ∈ setSeq id f l) :
    q ∈ l ∨ ∃ r ∈ l, q = f r := by
  simp only [setSeq, List.mem_map] at hq
  obtain ⟨r, hr, he⟩ := hq
  split at he
  · exact Or.inr ⟨r, hr, he.symm⟩
  · exact Or.inl (he ▸ hr)

theorem occ_filter (id : Int) (q : Seq) (b : Nat) : ∀ l : List Seq, (l.map (·.id)).Nodup →
    l.find? (·.id == id) = some q →
    occ (l.filter (·.id != id)) b + q.table.count b = occ l b := by
  intro l; induction l with
  | nil => simp
  | cons r l ih =>
    intro hnd hf
    simp only [List.map_cons, List.nodup_cons] at hnd
    rw [List.find?_cons] at hf
    by_cases hr : r.id = id
    · simp only [hr, BEq.rfl, Option.some.injEq] at hf
      subst hf
      have hn : ∀ x ∈ l, (x.id != id) = true := by
        intro x hx; have : x.id ∈ l.map (·.id) := List.mem_map_of_mem hx
        simp only [bne_iff_ne, ne_eq]; intro he; exact hnd.1 (hr ▸ he ▸ this)
      rw [List.filter_cons, List.filter_eq_self.mpr hn]
      simp [hr, occ]; omega
    · have : (r.id == id) = false := by simpa using hr
      simp only [this] at hf
      have := ih hnd.2 hf
      rw [List.filter_cons]
      simp only [bne_iff_ne, ne_eq, hr, not_false_eq_true, ↓reduceIte]
      simp only [occ, List.map_cons, List.sum_cons] at this ⊢
      omega

theorem lookup_some {s : St} {id : Int} {q : Seq} (h : lookup s id = some q) :
    q ∈ s.seqs ∧ q.id = id :=
  ⟨List.mem_of_find?_eq_some h, by simpa using List.find?_some h⟩

theorem lookup_none {s : St} {id : Int} (h : lookup s id = none) : id ∉ s.seqs.map (·.id) := by
  intro hm
  obtain ⟨r, hr, he⟩ := List.mem_map.mp hm
  exact List.find?_eq_none.mp h r hr (by simp [he])

theorem Inv.toJ {s : St} (h : Inv s) : J s (fun b => (occ s.seqs b : Int) + (s.retained b : Int)) :=
  ⟨h.cons, h.freeIff, h.nodup, h.freeLt⟩


/-! ## Theorem 2 (atomic refusal) and theorem 4 (accept-specs) -/

theorem alloc_err (s : St) (id : Int) (sh : List Int) (t : Int) :
    (alloc s id sh t).1 = false → (alloc s id sh t).2 = s := by
  unfold alloc
  repeat' split
  all_goals simp_all

theorem append_err (s : St) (id : Int) :
    (append s id).1 = false → (append s id).2 = s := by
  unfold append
  repeat' split
  all_goals simp_all

theorem retain_err (s : St) (bs : List Int) :
    (retain s bs).1 = false → (retain s bs).2 = s := by
  unfold retain; split <;> simp_all

theorem release_err (s : St) (bs : List Int) :
    (release s bs).1 = false → (release s bs).2 = s := by
  unfold release; split <;> simp_all

theorem relCheck_spec (s : St) : ∀ (bs : List Int) (cnt : Int → Nat), relCheck s bs cnt = true →
    ∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat ∧
      cnt b + bs.count b ≤ s.retained b.toNat := by
  intro bs
  induction bs with
  | nil => simp
  | cons a bs ih =>
    intro cnt h x hx
    simp only [relCheck, Bool.and_eq_true, held, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩ := h
    have ih' := ih _ h4
    by_cases hxa : x = a
    · subst hxa
      refine ⟨h0, h1, h2, ?_⟩
      by_cases hm : x ∈ bs
      · have := (ih' x hm).2.2.2
        simp only [upd, ↓reduceIte] at this
        simp only [List.count_cons_self]
        omega
      · simp only [List.count_cons_self, List.count_eq_zero_of_not_mem hm]
        omega
    · have hm : x ∈ bs := by simpa [hxa] using hx
      have := ih' x hm
      simp only [upd, hxa, ↓reduceIte] at this
      refine ⟨this.1, this.2.1, this.2.2.1, ?_⟩
      rw [List.count_cons_of_ne (Ne.symm hxa)]
      exact this.2.2.2

theorem release_accept (s : St) (bs : List Int) (h : (release s bs).1 = true) :
    ∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ bs.count b ≤ s.retained b.toNat := by
  unfold release at h
  split at h
  · intro b hb
    have := relCheck_spec s bs _ (by assumption) b hb
    exact ⟨this.1, this.2.1, by simpa using this.2.2.2⟩
  · simp at h

theorem retain_accept (s : St) (bs : List Int) (h : (retain s bs).1 = true) :
    ∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat := by
  unfold retain at h
  split at h
  · rename_i hall
    intro b hb
    have := List.all_eq_true.mp hall b hb
    simpa [held, and_assoc] using this
  · simp at h

theorem sharedOk_spec (s : St) : ∀ (sh seen : List Int), sharedOk s sh seen = true →
    (∀ b ∈ sh, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat) ∧ sh.Nodup ∧ ∀ b ∈ sh, b ∉ seen := by
  intro sh
  induction sh with
  | nil => simp
  | cons a sh ih =>
    intro seen h
    simp only [sharedOk, Bool.and_eq_true, held, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩ := h
    have h3' : a ∉ seen := by simpa using h3
    obtain ⟨ihA, ihB, ihC⟩ := ih _ h4
    refine ⟨?_, ?_, ?_⟩
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact ⟨h0, h1, h2⟩
      · exact ihA b hb
    · refine List.nodup_cons.mpr ⟨?_, ihB⟩
      intro ha
      exact ihC a ha (List.mem_cons_self ..)
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact h3'
      · intro hs; exact ihC b hb (List.mem_cons_of_mem _ hs)

theorem alloc_accept (s : St) (id : Int) (sh : List Int) (t : Int)
    (h : (alloc s id sh t).1 = true) :
    lookup s id = none ∧ 0 ≤ t ∧ sh.length ≤ t.toNat / s.bs ∧ sh.Nodup ∧
    (∀ b ∈ sh, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat) ∧
    ceilDiv t.toNat s.bs - sh.length ≤ s.freeRev.length := by
  unfold alloc at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  rename_i h1 h2 h3 h4 h5
  have hs := sharedOk_spec s sh [] (by simpa using h4)
  refine ⟨?_, by omega, by omega, hs.2.1, hs.1, by omega⟩
  simpa using h1


theorem alloc_ok_eq (s : St) (id : Int) (sh : List Int) (t : Int) (h : (alloc s id sh t).1 = true) :
    (alloc s id sh t).2 =
      { (takeN (ceilDiv t.toNat s.bs - sh.length) ((sh.map Int.toNat).foldl incr s)).1 with
        seqs := (takeN (ceilDiv t.toNat s.bs - sh.length) ((sh.map Int.toNat).foldl incr s)).1.seqs ++
          [⟨id, sh.map Int.toNat ++
            (takeN (ceilDiv t.toNat s.bs - sh.length) ((sh.map Int.toNat).foldl incr s)).2, t.toNat⟩] } := by
  unfold alloc at h ⊢
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  split at h
  · simp at h
  rename_i h1 h2 h3 h4 h5
  simp only [h1, h2, h3, h4, h5, ↓reduceIte, Bool.false_eq_true]

theorem Inv.of_J {s : St} (hJ : J s (fun b => (occ s.seqs b : Int) + (s.retained b : Int)))
    (ht : ∀ q ∈ s.seqs, ∀ b ∈ q.table, b < s.total) (hi : (s.seqs.map (·.id)).Nodup)
    (hb : 0 < s.bs) (hc : ∀ q ∈ s.seqs, q.table.length = ceilDiv q.len s.bs) : Inv s :=
  ⟨hJ.hE, hJ.freeIff, hJ.nodup, hJ.freeLt, ht, hi, hb, hc⟩

theorem relCheck_complete (s : St) : ∀ (bs : List Int) (cnt : Int → Nat),
    (∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat ∧
      cnt b + bs.count b ≤ s.retained b.toNat) → relCheck s bs cnt = true := by
  intro bs
  induction bs with
  | nil => intro _ _; rfl
  | cons a bs ih =>
    intro cnt h
    obtain ⟨h0, h1, h2, h3⟩ := h a (List.mem_cons_self ..)
    simp only [relCheck, Bool.and_eq_true, held, decide_eq_true_eq]
    refine ⟨⟨⟨⟨h0, h1⟩, h2⟩, ?_⟩, ih _ ?_⟩
    · simp only [List.count_cons_self] at h3; omega
    · intro x hx
      obtain ⟨x0, x1, x2, x3⟩ := h x (List.mem_cons_of_mem _ hx)
      refine ⟨x0, x1, x2, ?_⟩
      simp only [upd]
      by_cases hxa : x = a
      · subst hxa; simp only [↓reduceIte, List.count_cons_self] at x3 ⊢; omega
      · simp only [hxa, ↓reduceIte]; rw [List.count_cons_of_ne (Ne.symm hxa)] at x3; exact x3

/-- Release accepts exactly when every block is held and has at least as many
Retains as it has occurrences. -/
theorem release_ok_iff (s : St) (bs : List Int) :
    (release s bs).1 = true ↔
      ∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat ∧
        bs.count b ≤ s.retained b.toNat := by
  constructor
  · intro h b hb
    unfold release at h
    split at h
    · have := relCheck_spec s bs _ (by assumption) b hb
      exact ⟨this.1, this.2.1, this.2.2.1, by simpa using this.2.2.2⟩
    · simp at h
  · intro h
    have hc := relCheck_complete s bs (fun _ => 0) (fun b hb => by
      obtain ⟨h0, h1, h2, h3⟩ := h b hb; exact ⟨h0, h1, h2, by simpa using h3⟩)
    simp [release, hc]

/-- Retain accepts exactly when every block is held. -/
theorem retain_ok_iff (s : St) (bs : List Int) :
    (retain s bs).1 = true ↔ ∀ b ∈ bs, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat := by
  constructor
  · exact retain_accept s bs
  · intro h
    have hc : bs.all (held s) = true :=
      List.all_eq_true.mpr fun b hb => by simpa [held, and_assoc] using h b hb
    simp [retain, hc]

theorem sharedOk_complete (s : St) : ∀ (sh seen : List Int),
    (∀ b ∈ sh, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat) → sh.Nodup → (∀ b ∈ sh, b ∉ seen) →
    sharedOk s sh seen = true := by
  intro sh
  induction sh with
  | nil => intro _ _ _ _; rfl
  | cons a sh ih =>
    intro seen h hnd hs
    obtain ⟨h0, h1, h2⟩ := h a (List.mem_cons_self ..)
    have hnd' := List.nodup_cons.mp hnd
    simp only [sharedOk, Bool.and_eq_true, held, decide_eq_true_eq]
    refine ⟨⟨⟨⟨h0, h1⟩, h2⟩, by simpa using hs a (List.mem_cons_self ..)⟩, ih _ ?_ hnd'.2 ?_⟩
    · exact fun b hb => h b (List.mem_cons_of_mem _ hb)
    · intro b hb hm
      rcases List.mem_cons.mp hm with rfl | hm
      · exact hnd'.1 hb
      · exact hs b (List.mem_cons_of_mem _ hb) hm

/-- AllocSequence accepts exactly under its checks. -/
theorem alloc_ok_iff (s : St) (id : Int) (sh : List Int) (t : Int) :
    (alloc s id sh t).1 = true ↔
      (lookup s id = none ∧ 0 ≤ t ∧ sh.length ≤ t.toNat / s.bs ∧ sh.Nodup ∧
        (∀ b ∈ sh, 0 ≤ b ∧ b < s.total ∧ 0 < s.holders b.toNat) ∧
        ceilDiv t.toNat s.bs - sh.length ≤ s.freeRev.length) := by
  constructor
  · exact alloc_accept s id sh t
  · intro ⟨h1, h2, h3, h4, h5, h6⟩
    have hso := sharedOk_complete s sh [] h5 h4 (by simp)
    unfold alloc
    simp only [h1, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hso, Bool.not_true]
    have n1 : ¬ t < 0 := by omega
    have n2 : ¬ sh.length > t.toNat / s.bs := by omega
    have n3 : ¬ s.freeRev.length < ceilDiv t.toNat s.bs - sh.length := by omega
    simp only [n1, n2, n3, ↓reduceIte]

/-! ## Capacity arithmetic and list helpers -/

theorem ceilDiv_succ {n bs : Nat} (hb : 0 < bs) :
    ceilDiv (n + 1) bs = ceilDiv n bs + (if n % bs = 0 then 1 else 0) := by
  unfold ceilDiv
  rw [Nat.succ_div, Nat.add_mod_eq_ite]
  simp only [Nat.dvd_iff_mod_eq_zero, Nat.add_mod_eq_ite]
  have hr := Nat.mod_lt n hb
  by_cases h1 : bs = 1
  · subst h1; simp [Nat.mod_one]
  · have h1' : 1 % bs = 1 := Nat.mod_eq_of_lt (by omega)
    rw [h1']
    repeat' split
    all_goals omega

theorem div_le_ceilDiv (n bs : Nat) : n / bs ≤ ceilDiv n bs := by
  unfold ceilDiv; split <;> omega

theorem takeN_length : ∀ (n : Nat) (s : St), n ≤ s.freeRev.length → (takeN n s).2.length = n := by
  intro n
  induction n with
  | zero => intro s _; rfl
  | succ n ih =>
    intro s hn
    match hfr : s.freeRev with
    | [] => rw [hfr] at hn; simp at hn
    | b :: rest =>
      have ht : take s = some (b, { s with freeRev := rest, holders := upd s.holders b 1 }) := by
        simp [take, hfr]
      simp only [takeN, ht, List.length_cons]
      rw [ih _ (by rw [hfr] at hn; simp at hn; simp; omega)]

theorem nodup_map_inj {α β : Type} (g : α → β) : ∀ (l : List α), (l.map g).Nodup →
    ∀ r ∈ l, ∀ q ∈ l, g r = g q → r = q := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
    intro hnd r hr q hq he
    simp only [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.mp hr with h1 | h1 <;> rcases List.mem_cons.mp hq with h2 | h2
    · rw [h1, h2]
    · subst h1; exact absurd (he ▸ List.mem_map_of_mem (f := g) h2) hnd.1
    · subst h2; exact absurd (he.symm ▸ List.mem_map_of_mem (f := g) h1) hnd.1
    · exact ih hnd.2 r h1 q h2 he

theorem setSeq_mem' (id : Int) (f : Seq → Seq) (l : List Seq) (q : Seq) (hq : q ∈ setSeq id f l) :
    q ∈ l ∨ ∃ r ∈ l, r.id = id ∧ q = f r := by
  simp only [setSeq, List.mem_map] at hq
  obtain ⟨r, hr, he⟩ := hq
  split at he
  · exact Or.inr ⟨r, hr, by assumption, he.symm⟩
  · exact Or.inl (he ▸ hr)

theorem count_map_toNat (x : Int) (hx : 0 ≤ x) : ∀ bs : List Int, (∀ y ∈ bs, 0 ≤ y) →
    (bs.map Int.toNat).count x.toNat = bs.count x := by
  intro bs
  induction bs with
  | nil => intro _; rfl
  | cons y bs ih =>
    intro h
    have hy := h y (List.mem_cons_self ..)
    rw [List.map_cons, List.count_cons, List.count_cons, ih (fun z hz => h z (List.mem_cons_of_mem _ hz))]
    by_cases hyx : y = x
    · subst hyx; simp
    · have : y.toNat ≠ x.toNat := by omega
      simp [hyx, this]

/-! ## Theorem 1: conservation, for every operation -/

theorem inv_init (bs total : Nat) (hb : 0 < bs) : Inv (init bs total) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hb, ?_⟩
  · intro b _; simp [init, occ]
  · intro b hb; simp only [init] at hb ⊢; simp [hb]
  · simp only [init]; exact List.pairwise_reverse.mpr (List.nodup_range.imp (fun h => Ne.symm h))
  · intro b hb; simpa [init] using hb
  · simp [init]
  · simp [init]
  · simp [init]

theorem inv_alloc (s : St) (id : Int) (sh : List Int) (t : Int) (h : Inv s) :
    Inv (alloc s id sh t).2 := by
  cases hok : (alloc s id sh t).1
  · rw [alloc_err s id sh t hok]; exact h
  obtain ⟨hlk, _, hcov, _, hsh, hfree⟩ := alloc_accept s id sh t hok
  rw [alloc_ok_eq s id sh t hok]
  -- shared increments
  have hJ1 := J_foldl_incr incr (fun _ _ => ⟨rfl, rfl, rfl⟩) (sh.map Int.toNat) s _ h.toJ (by
    intro b hb
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hb
    obtain ⟨h0, hlt, hne⟩ := hsh x hx
    refine ⟨by omega, ?_⟩
    have := h.cons x.toNat (by omega)
    omega)
  obtain ⟨f1, f2, f3, f4⟩ := foldl_incr_fields (sh.map Int.toNat) s
  -- takes
  have hfree' : ceilDiv t.toNat s.bs - sh.length ≤ ((sh.map Int.toNat).foldl incr s).freeRev.length := by
    rw [f4]; exact hfree
  have hlen := takeN_length _ _ hfree'
  have hJ2 := J_takeN (ceilDiv t.toNat s.bs - sh.length) ((sh.map Int.toNat).foldl incr s) _ hJ1.1 hfree'
  have hdl := div_le_ceilDiv t.toNat s.bs
  generalize takeN (ceilDiv t.toNat s.bs - sh.length) ((sh.map Int.toNat).foldl incr s) = R at hJ2 hlen ⊢
  obtain ⟨hJ2, hlt2, ht2, hs2, hr2, hb2⟩ := hJ2
  apply Inv.of_J
  · dsimp only
    refine J.congr (J.of_fields hJ2 rfl rfl rfl) ?_
    intro b _
    simp only [hs2, f1, occ_append, hr2, f2, List.count_append]
    push_cast; omega
  · dsimp only
    intro q hq b hb
    simp only [hs2, f1, List.mem_append, List.mem_singleton] at hq
    simp only [ht2, hJ1.2]
    rcases hq with hq | rfl
    · exact h.tblLt q hq b hb
    · rcases List.mem_append.mp hb with hb | hb
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hb
        have := hsh x hx; omega
      · have := hlt2 b hb; rwa [hJ1.2] at this
  · dsimp only
    simp only [hs2, f1, List.map_append, List.map_cons, List.map_nil]
    exact List.nodup_append.mpr ⟨h.ids, by simp, by
      intro a ha b hb; simp at hb; subst hb; intro he; subst he; exact lookup_none hlk ha⟩
  · dsimp only; rw [hb2, f3]; exact h.bsPos
  · dsimp only
    intro q hq
    simp only [hs2, f1, List.mem_append, List.mem_singleton] at hq
    rw [hb2, f3]
    rcases hq with hq | rfl
    · exact h.cap q hq
    · simp only [List.length_append, List.length_map, hlen]
      omega

theorem inv_append (s : St) (id : Int) (h : Inv s) : Inv (append s id).2 := by
  unfold append
  split
  · exact h
  rename_i q hq
  obtain ⟨hqm, hqid⟩ := lookup_some hq
  have hidm : id ∈ s.seqs.map (·.id) := List.mem_map.mpr ⟨q, hqm, hqid⟩
  have hq1 : ∀ r ∈ s.seqs, r.id = id → r = q := fun r hr he =>
    nodup_map_inj (·.id) s.seqs h.ids r hr q hqm (he.trans hqid.symm)
  have hcs := ceilDiv_succ (n := q.len) h.bsPos
  have hcq := h.cap q hqm
  split
  · exact h
  split
  · rename_i hmod
    split
    · exact h
    rename_i b s1 ht
    obtain ⟨hJ, hb, hE0, htot, hseq, hret, hbs, _⟩ := J_take h.toJ ht
    apply Inv.of_J
    · dsimp only
      refine J.congr (J.of_fields hJ rfl rfl rfl) ?_
      intro x _
      rw [hseq, occ_setSeq id _ [b] (fun r => rfl) x s.seqs h.ids hidm, hret]
      simp only [upd, List.count_singleton]
      by_cases hxb : x = b
      · subst hxb; simp; omega
      · have : (b == x) = false := by simp; omega
        simp [hxb, this]
    · dsimp only
      intro r hr x hx
      rw [hseq] at hr; rw [htot]
      rcases setSeq_mem id _ s.seqs r hr with hr | ⟨r0, hr0, rfl⟩
      · exact h.tblLt r hr x hx
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact h.tblLt r0 hr0 x hx
        · exact hb
    · dsimp only
      rw [hseq, setSeq_ids id (fun r : Seq => { r with table := r.table ++ [b], len := r.len + 1 })
        (fun _ => rfl)]
      exact h.ids
    · dsimp only; rw [hbs]; exact h.bsPos
    · dsimp only
      intro r hr
      rw [hseq] at hr; rw [hbs]
      rcases setSeq_mem' id _ s.seqs r hr with hr | ⟨r0, hr0, hid, rfl⟩
      · exact h.cap r hr
      · obtain rfl := hq1 r0 hr0 hid
        simp only [List.length_append, List.length_singleton, hcq, hcs, hmod]
        simp
  · rename_i hmod
    apply Inv.of_J
    · dsimp only
      refine J.congr (J.of_fields h.toJ rfl rfl rfl) ?_
      intro x _
      rw [occ_setSeq id _ [] (fun r => by simp) x s.seqs h.ids hidm]; simp
    · dsimp only; intro r hr x hx
      rcases setSeq_mem id _ s.seqs r hr with hr | ⟨r0, hr0, rfl⟩
      · exact h.tblLt r hr x hx
      · exact h.tblLt r0 hr0 x hx
    · dsimp only
      rw [setSeq_ids id (fun r : Seq => { r with len := r.len + 1 }) (fun _ => rfl)]
      exact h.ids
    · exact h.bsPos
    · dsimp only
      intro r hr
      rcases setSeq_mem' id _ s.seqs r hr with hr | ⟨r0, hr0, hid, rfl⟩
      · exact h.cap r hr
      · obtain rfl := hq1 r0 hr0 hid
        simp only [hcq, hcs, hmod]
        simp

theorem inv_free (s : St) (id : Int) (h : Inv s) : Inv (free s id) := by
  unfold free
  split
  · exact h
  rename_i q hq
  obtain ⟨hqm, hqid⟩ := lookup_some hq
  obtain ⟨d1, d2, d3⟩ := foldl_drop_fields q.table s
  have hJ := J_foldl_drop drop (fun _ _ => ⟨rfl, rfl, rfl⟩) q.table s _ h.toJ
    (fun b hb => h.tblLt q hqm b hb) (by
      intro b; have := count_le_occ s.seqs q b hqm; omega)
  apply Inv.of_J
  · dsimp only
    refine J.congr (J.of_fields hJ.1 rfl rfl rfl) ?_
    intro x _
    have := occ_filter id q x s.seqs h.ids hq
    rw [d1, d2]; omega
  · dsimp only; intro r hr x hx; rw [hJ.2]; rw [d1] at hr
    exact h.tblLt r (List.mem_filter.mp hr).1 x hx
  · dsimp only; rw [d1]
    exact h.ids.sublist ((List.filter_sublist).map _)
  · dsimp only; rw [d3]; exact h.bsPos
  · dsimp only; intro r hr; rw [d1] at hr; rw [d3]
    exact h.cap r (List.mem_filter.mp hr).1

theorem inv_retain (s : St) (bs : List Int) (h : Inv s) : Inv (retain s bs).2 := by
  cases hok : (retain s bs).1
  · rw [retain_err s bs hok]; exact h
  have hacc := retain_accept s bs hok
  have hshape : (retain s bs).2 = (bs.map Int.toNat).foldl incrR s := by
    unfold retain at hok ⊢; split at hok <;> simp_all
  rw [hshape]
  obtain ⟨r1, r2, r3⟩ := foldl_incrR_fields (bs.map Int.toNat) s
  have hJ := J_foldl_incr incrR (fun _ _ => ⟨rfl, rfl, rfl⟩) (bs.map Int.toNat) s _ h.toJ (by
    intro b hb; obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hb
    obtain ⟨h0, hlt, hne⟩ := hacc x hx
    refine ⟨by omega, ?_⟩; have := h.cons x.toNat (by omega); omega)
  apply Inv.of_J
  · refine J.congr hJ.1 ?_
    intro x _; rw [r1, r3]; push_cast; omega
  · intro r hr x hx; rw [hJ.2]; rw [r1] at hr; exact h.tblLt r hr x hx
  · rw [r1]; exact h.ids
  · rw [r2]; exact h.bsPos
  · rw [r1, r2]; exact h.cap

theorem inv_release (s : St) (bs : List Int) (h : Inv s) : Inv (release s bs).2 := by
  cases hok : (release s bs).1
  · rw [release_err s bs hok]; exact h
  have hacc := release_accept s bs hok
  have hshape : (release s bs).2 = (bs.map Int.toNat).foldl dropR s := by
    unfold release at hok ⊢; split at hok <;> simp_all
  rw [hshape]
  have hr : ∀ b, (bs.map Int.toNat).count b ≤ s.retained b := by
    intro b
    by_cases hm : b ∈ bs.map Int.toNat
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hm
      obtain ⟨h0, _, h2⟩ := hacc x hx
      rw [count_map_toNat x h0 bs (fun y hy => (hacc y hy).1)]
      exact h2
    · rw [List.count_eq_zero_of_not_mem hm]; omega
  obtain ⟨r1, r2, r3⟩ := foldl_dropR_fields (bs.map Int.toNat) s hr
  have hJ := J_foldl_drop dropR (fun _ _ => ⟨rfl, rfl, rfl⟩) (bs.map Int.toNat) s _ h.toJ (by
    intro b hb; obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hb
    have := hacc x hx; omega) (by intro b; have := hr b; omega)
  apply Inv.of_J
  · refine J.congr hJ.1 ?_
    intro x _; rw [r1, r3]; have := hr x; omega
  · intro r hr' x hx; rw [hJ.2]; rw [r1] at hr'; exact h.tblLt r hr' x hx
  · rw [r1]; exact h.ids
  · rw [r2]; exact h.bsPos
  · rw [r1, r2]; exact h.cap

/-! ## No two owners -/

/-- A block in a live sequence's table is held and is not on the free list, so
`take` cannot hand it to another sequence. -/
theorem table_not_free (s : St) (h : Inv s) (q : Seq) (hq : q ∈ s.seqs) (b : Nat) (hb : b ∈ q.table) :
    0 < s.holders b ∧ b ∉ s.freeRev := by
  have hlt := h.tblLt q hq b hb
  have h1 := count_le_occ s.seqs q b hq
  have h2 : 0 < q.table.count b := List.count_pos_iff.mpr hb
  have hc := h.cons b hlt
  refine ⟨by omega, fun hm => ?_⟩
  have := (h.freeIff b hlt).mp hm
  omega

/-- Each table covers its sequence's length: `len(table) = ceil(len / bs)`. -/
theorem table_capacity (s : St) (h : Inv s) (q : Seq) (hq : q ∈ s.seqs) :
    q.table.length = ceilDiv q.len s.bs :=
  h.cap q hq

/-! ## Theorem 3: take hands out only unheld blocks -/

theorem take_fresh (s s' : St) (b : Nat) (h : Inv s) (ht : take s = some (b, s')) :
    b < s.total ∧ s.holders b = 0 ∧ occ s.seqs b = 0 ∧ s.retained b = 0 := by
  obtain ⟨_, hb, hE0, _⟩ := J_take h.toJ ht
  have := h.cons b hb
  refine ⟨hb, by omega, by omega, by omega⟩





end ServeCert.Kv
