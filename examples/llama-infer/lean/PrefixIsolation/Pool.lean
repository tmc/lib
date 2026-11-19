import PrefixIsolation.Model

/-!
# Pool

The block pool's invariant: every valid entry's KV rows were computed from
the sequence `pctx` records, and its lineage (parent slot and generation)
names the entry holding that sequence's previous block. Hashes play no
part: a match is sound for any hash values, colliding or not.
-/

namespace PrefixIsolation

/-- The fields of an entry the invariant reads. -/
structure Meta where
  valid : Bool
  parentSlot : Option Nat
  parentGen : Nat
  gen : Nat
  tokens : List Tok

def Entry.meta (e : Entry) : Meta := ⟨e.valid, e.parentSlot, e.parentGen, e.gen, e.tokens⟩

/-- `PoolInv B v ng d`: the invariant of a pool whose entries are `v` and
whose next generation counter is `ng`, on the device `d`. -/
structure PoolInv (B : Nat) (v : List Meta) (ng : Nat) (d : Dev) : Prop where
  gens : ∀ (i : Nat) (e : Meta), v[i]? = some e → e.gen ≤ ng ∧ e.parentGen ≤ ng
  rows : ∀ (i : Nat) (e : Meta), v[i]? = some e → e.valid = true →
    B ≤ (d.pctx i).length ∧
    ∀ o, o < B → d.pkv i o = .row ((d.pctx i).take ((d.pctx i).length - B + o + 1))
  root : ∀ (i : Nat) (e : Meta), v[i]? = some e → e.valid = true → e.parentSlot = none → d.pctx i = e.tokens
  link : ∀ (i : Nat) (e : Meta) (q : Nat) (f : Meta), v[i]? = some e → e.valid = true → e.parentSlot = some q →
    v[q]? = some f → f.valid = true → f.gen = e.parentGen → d.pctx i = d.pctx q ++ e.tokens

def Pool.Inv (B : Nat) (p : Pool) (d : Dev) : Prop := PoolInv B (p.slots.map Entry.meta) p.nextGen d

theorem PoolInv.congr {B : Nat} {v : List Meta} {ng : Nat} {d d' : Dev} (h : PoolInv B v ng d) (hk : d'.pkv = d.pkv)
    (hc : d'.pctx = d.pctx) : PoolInv B v ng d' := by
  obtain ⟨g, r, ro, l⟩ := h
  exact ⟨g, by rw [hk, hc]; exact r, by rw [hc]; exact ro, by rw [hc]; exact l⟩

theorem Pool.Inv.congr {B : Nat} {p : Pool} {d d' : Dev} (h : p.Inv B d) (hk : d'.pkv = d.pkv)
    (hc : d'.pctx = d.pctx) : p.Inv B d' := PoolInv.congr h hk hc

theorem meta_getElem? {p : Pool} {i : Nat} {e : Entry} (h : p.slots[i]? = some e) :
    (p.slots.map Entry.meta)[i]? = some e.meta := by
  simp [List.getElem?_map, h]

theorem map_set_getD_meta (l : List Entry) (i : Nat) (f : Entry → Entry)
    (hf : ∀ e, (f e).meta = e.meta) :
    (l.set i (f (l.getD i {}))).map Entry.meta = l.map Entry.meta := by
  apply List.ext_getElem?
  intro j
  simp only [List.getElem?_map, List.getElem?_set]
  split
  · rename_i hij
    subst hij
    split
    · rename_i hi
      simp [hf, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
    · rename_i hi
      simp [List.getElem?_eq_none (Nat.le_of_not_lt hi)]
  · rfl

theorem touch_meta (p : Pool) (i : Nat) : (p.touch i).slots.map Entry.meta = p.slots.map Entry.meta := by
  unfold Pool.touch
  exact map_set_getD_meta p.slots i (fun e => { e with lastUsed := p.clock + 1 }) (fun _ => rfl)

theorem Pool.Inv.touch {B : Nat} {p : Pool} {d : Dev} (h : p.Inv B d) (i : Nat) : (p.touch i).Inv B d := by
  unfold Pool.Inv at *
  rw [touch_meta]
  exact h

/-- Clearing an entry's valid flag keeps the invariant. -/
theorem PoolInv.setInvalid {B : Nat} {v : List Meta} {ng : Nat} {d : Dev} (h : PoolInv B v ng d) (i : Nat) (e : Meta)
    (he : v[i]? = some e) : PoolInv B (v.set i { e with valid := false }) ng d := by
  obtain ⟨g, r, ro, l⟩ := h
  have get : ∀ (j : Nat) (m : Meta), (v.set i { e with valid := false })[j]? = some m →
      ∃ m' : Meta, v[j]? = some m' ∧ m.parentSlot = m'.parentSlot ∧ m.parentGen = m'.parentGen ∧
        m.gen = m'.gen ∧ m.tokens = m'.tokens ∧ (m.valid = true → m'.valid = true) := by
    intro j m hm
    rw [List.getElem?_set] at hm
    split at hm
    · rename_i hij
      subst hij
      split at hm
      · cases hm; exact ⟨e, he, rfl, rfl, rfl, rfl, by simp⟩
      · cases hm
    · exact ⟨m, hm, rfl, rfl, rfl, rfl, id⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j m hm
    obtain ⟨m', hm', -, hpg, hg, -, -⟩ := get j m hm
    rw [hpg, hg]; exact g j m' hm'
  · intro j m hm hv
    obtain ⟨m', hm', -, -, -, -, hv'⟩ := get j m hm
    exact r j m' hm' (hv' hv)
  · intro j m hm hv hp
    obtain ⟨m', hm', hps, -, -, ht, hv'⟩ := get j m hm
    rw [ht]; exact ro j m' hm' (hv' hv) (hps ▸ hp)
  · intro j m q f hm hv hp hf hfv hfg
    obtain ⟨m', hm', hps, hpg, -, ht, hv'⟩ := get j m hm
    obtain ⟨f', hf', -, -, hg, -, hfv'⟩ := get q f hf
    rw [ht]
    exact l j m' q f' hm' (hv' hv) (hps ▸ hp) hf' (hfv' hfv) (by rw [← hg, hfg, hpg])

/-- `PrevOk B d toks b prev`: the previous block of the chain, if any, holds
the sequence `toks` up to block `b`. -/
def PrevOk (B : Nat) (d : Dev) (toks : List Tok) (b : Nat) : Option Nat → Prop
  | none => b = 0
  | some q => d.pctx q = toks.take (b * B)

theorem take_blk (B b : Nat) (toks : List Tok) :
    toks.take (b * B) ++ blk B toks b = toks.take (b * B + B) := by
  unfold blk; rw [List.take_add]

/-- A hit holds the sequence through its block, and is valid. -/
theorem hit_ctx {B : Nat} {p : Pool} {d : Dev} {toks : List Tok} {b h parent : Nat}
    {prev : Option Nat} {i : Nat} (hi : p.Inv B d) (hp : PrevOk B d toks b prev)
    (hh : hit p h parent prev (blk B toks b) = some i) :
    ∃ e, p.slots[i]? = some e ∧ e.valid = true ∧ d.pctx i = toks.take (b * B + B) := by
  unfold hit at hh
  split at hh
  · cases hh
  · split at hh
    · cases hh
    · rename_i e he
      split at hh
      · rename_i hc
        cases hh
        obtain ⟨hv, -, -, ht, hl⟩ := hc
        refine ⟨e, he, by simpa using hv, ?_⟩
        have hv' : e.meta.valid = true := by simpa [Entry.meta] using hv
        have hm := meta_getElem? he
        cases prev with
        | none =>
          simp only [PrevOk] at hp
          subst hp
          simp only [lineage, decide_eq_true_eq] at hl
          rw [hi.root _ _ hm hv' hl.1]
          simp only [Entry.meta, ← take_blk B 0 toks, ht]; simp
        | some q =>
          simp only [lineage] at hl
          split at hl
          · rename_i f hf
            simp only [decide_eq_true_eq] at hl
            obtain ⟨hfv, hps, hpg⟩ := hl
            rw [hi.link _ _ q f.meta hm hv' hps (meta_getElem? hf) hfv hpg.symm]
            simp only [PrevOk] at hp
            rw [hp, ← take_blk]
            simp [Entry.meta, ht]
          · cases hl
      · cases hh

theorem pctx_rows {B : Nat} {c toks : List Tok} {n o : Nat} (hc : c = toks.take (n + B))
    (hn : n + B ≤ toks.length) (ho : o < B) :
    c.take (c.length - B + o + 1) = toks.take (n + o + 1) := by
  subst hc
  rw [List.take_take, List.length_take]
  congr 1
  omega

/-- matchLoop returns blocks whose pool rows were computed from `toks`. -/
theorem matchLoop_spec {B : Nat} {d : Dev} {toks : List Tok} :
    ∀ (hs : List Nat) (b parent : Nat) (prev : Option Nat) (p : Pool),
      p.Inv B d → PrevOk B d toks b prev → (b + hs.length) * B ≤ toks.length →
      (matchLoop B toks p hs b parent prev).1.Inv B d ∧
      ∀ k (hk : k < (matchLoop B toks p hs b parent prev).2.length), ∀ o, o < B →
        d.pkv ((matchLoop B toks p hs b parent prev).2[k]) o = .row (toks.take ((b + k) * B + o + 1)) := by
  intro hs
  induction hs with
  | nil => intro b parent prev p hi _ _; exact ⟨hi, fun k hk => by simp [matchLoop] at hk⟩
  | cons h hs ih =>
    intro b parent prev p hi hp hlen
    cases hh : hit p h parent prev (blk B toks b) with
    | none => simp only [matchLoop, hh]; exact ⟨hi, fun k hk => by simp at hk⟩
    | some i =>
      simp only [matchLoop, hh]
      obtain ⟨e, he, hv, hc⟩ := hit_ctx hi hp hh
      have hlen' : (b + 1 + hs.length) * B ≤ toks.length := by
        simp only [List.length_cons] at hlen; rwa [Nat.add_assoc, Nat.add_comm 1]
      have hb : b * B + B ≤ toks.length := by
        have : (b + 1) * B ≤ (b + 1 + hs.length) * B := Nat.mul_le_mul_right _ (by omega)
        rw [Nat.succ_mul] at this; omega
      obtain ⟨ih1, ih2⟩ := ih (b + 1) h (some i) (p.touch i) (hi.touch i)
        (by simp only [PrevOk]; rw [hc, Nat.succ_mul]) hlen'
      refine ⟨ih1, ?_⟩
      intro k hk o ho
      cases k with
      | zero =>
        simp only [List.getElem_cons_zero, Nat.add_zero]
        obtain ⟨-, hrows⟩ := hi.rows i e.meta (meta_getElem? he) (by simpa [Entry.meta] using hv)
        rw [hrows o ho, pctx_rows hc hb ho]
      | succ k =>
        simp only [List.getElem_cons_succ]
        rw [ih2 k (by simpa using hk) o ho, show b + 1 + k = b + (k + 1) by omega]

theorem maxPrefixBlocks_mul (B n : Nat) : maxPrefixBlocks B n * B < n ∨ n = 0 := by
  unfold maxPrefixBlocks
  split
  · omega
  · have := Nat.div_mul_le_self (n - 1) B; omega

theorem matchLoop_length (B : Nat) (toks : List Tok) :
    ∀ (hs : List Nat) (b parent : Nat) (prev : Option Nat) (p : Pool),
      (matchLoop B toks p hs b parent prev).2.length ≤ hs.length := by
  intro hs
  induction hs with
  | nil => intro b parent prev p; simp [matchLoop]
  | cons h hs ih =>
    intro b parent prev p
    cases hh : hit p h parent prev (blk B toks b) with
    | none => simp [matchLoop, hh]
    | some i => simp only [matchLoop, hh, List.length_cons]; have := ih (b + 1) h (some i) (p.touch i); omega

/-- matchPrompt returns blocks whose pool rows were computed from `toks`,
fewer than the prompt has. -/
theorem matchPrompt_spec {B : Nat} {d : Dev} {p : Pool} {toks : List Tok} (hashes : List Nat)
    (hi : p.Inv B d) :
    (matchPrompt B p toks hashes).1.Inv B d ∧
    (toks ≠ [] → (matchPrompt B p toks hashes).2.length * B < toks.length) ∧
    ∀ k (hk : k < (matchPrompt B p toks hashes).2.length), ∀ o, o < B →
      d.pkv ((matchPrompt B p toks hashes).2[k]) o = .row (toks.take (k * B + o + 1)) := by
  unfold matchPrompt
  split
  · rename_i he
    refine ⟨hi, fun hne => ?_, fun k hk => by simp at hk⟩
    simp_all
  · rename_i hne
    have hne' : toks ≠ [] := by simpa using hne
    have hm : maxPrefixBlocks B toks.length * B < toks.length := by
      rcases maxPrefixBlocks_mul B toks.length with h | h
      · exact h
      · simp_all
    have hl := matchLoop_length B toks (hashes.take (maxPrefixBlocks B toks.length)) 0 0 none p
    have hle : (hashes.take (maxPrefixBlocks B toks.length)).length ≤ maxPrefixBlocks B toks.length := by
      simp only [List.length_take]; exact Nat.min_le_left _ _
    have hlen : (0 + (hashes.take (maxPrefixBlocks B toks.length)).length) * B ≤ toks.length := by
      rw [Nat.zero_add]; have := Nat.mul_le_mul_right B hle; omega
    obtain ⟨h1, h2⟩ := matchLoop_spec _ 0 0 none p hi rfl hlen
    refine ⟨h1, fun _ => ?_, fun k hk o ho => by rw [h2 k hk o ho, Nat.zero_add]⟩
    have := Nat.mul_le_mul_right B (Nat.le_trans hl hle)
    omega

end PrefixIsolation

namespace PrefixIsolation

theorem Pool.Inv.drop {B : Nat} {p : Pool} {d : Dev} (hi : p.Inv B d) (h : Nat) : (p.drop h).Inv B d := by
  unfold Pool.drop
  cases hf : find h p.byHash with
  | none => exact hi
  | some i =>
    cases he : p.slots[i]? with
    | none => simpa [he] using hi
    | some e =>
      simp only [he]
      unfold Pool.Inv
      simp only [List.map_set]
      exact PoolInv.setInvalid hi i e.meta (meta_getElem? he)

theorem getD_gen_le {B : Nat} {p : Pool} {d : Dev} (hi : p.Inv B d) (q : Nat) :
    (p.slots.getD q {}).gen ≤ p.nextGen := by
  rw [List.getD_eq_getElem?_getD]
  cases hq : p.slots[q]? with
  | none => simp
  | some e => simpa [Entry.meta] using (hi.gens q e.meta (meta_getElem? hq)).1

/-- `own_of_le`: rows `[0, n)` own implies rows `[0, m)` own for `m ≤ n`. -/
theorem own_mono {kv : Rows} {s : Nat} {seq : List Tok} {m n : Nat} (h : own kv s seq n) (hmn : m ≤ n) :
    own kv s seq m := fun j hj => h j (Nat.lt_of_lt_of_le hj hmn)

/-- Storing a block whose slot rows were computed from `toks` keeps the
invariant, once the device copies the rows. -/
theorem Pool.Inv.put {B : Nat} {p : Pool} {d : Dev} {toks : List Tok} {s b j h parent : Nat}
    {prev : Option Nat} (hi : p.Inv B d) (hp : PrevOk B d toks b prev)
    (hown : own d.kv s toks (b * B + B)) (hlen : b * B + B ≤ toks.length) :
    (p.put j h parent prev (blk B toks b)).Inv B (copy1 B s toks d (b, j)) ∧
    PrevOk B (copy1 B s toks d (b, j)) toks (b + 1) (some j) := by
  have hpg : p.genOf prev ≤ p.nextGen := by
    cases prev with
    | none => simp [Pool.genOf]
    | some q => exact getD_gen_le hi q
  have hctx : (copy1 B s toks d (b, j)).pctx j = toks.take (b * B + B) := by
    simp [copy1, Nat.succ_mul]
  refine ⟨?_, by simp only [PrevOk]; rw [hctx, Nat.succ_mul]⟩
  generalize hpgv : p.genOf prev = pg at hpg
  have hv : ∀ i (e : Meta), ((p.put j h parent prev (blk B toks b)).slots.map Entry.meta)[i]? = some e →
      (i = j ∧ j < p.slots.length ∧ e = ⟨true, prev, pg, p.nextGen + 1, blk B toks b⟩) ∨
      (i ≠ j ∧ (p.slots.map Entry.meta)[i]? = some e) := by
    intro i e he
    simp only [Pool.put, hpgv, List.map_set, List.getElem?_set, List.length_map] at he
    split at he
    · rename_i hij
      subst hij
      split at he
      · cases he; exact Or.inl ⟨rfl, by assumption, rfl⟩
      · cases he
    · exact Or.inr ⟨fun h => by rename_i hn; exact hn h.symm, he⟩
  have hnext : (p.put j h parent prev (blk B toks b)).nextGen = p.nextGen + 1 := rfl
  have hkv : ∀ i, i ≠ j → (copy1 B s toks d (b, j)).pkv i = d.pkv i := by
    intro i hij; funext o; simp [copy1, hij]
  have hcx : ∀ i, i ≠ j → (copy1 B s toks d (b, j)).pctx i = d.pctx i := by
    intro i hij; simp [copy1, hij]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i e he
    rw [hnext]
    rcases hv i e he with ⟨-, -, rfl⟩ | ⟨-, he⟩
    · exact ⟨Nat.le_refl _, by simp; omega⟩
    · have := hi.gens i e he; omega
  · intro i e he hev
    rcases hv i e he with ⟨rfl, -, rfl⟩ | ⟨hij, he⟩
    · refine ⟨by rw [hctx, List.length_take, Nat.min_eq_left hlen]; omega, fun o ho => ?_⟩
      rw [hctx]
      simp only [copy1, ho, and_self, ite_true]
      rw [hown (b * B + o) (by omega), pctx_rows rfl hlen ho]
    · rw [hkv i hij, hcx i hij]; exact hi.rows i e he hev
  · intro i e he hev hps
    rcases hv i e he with ⟨rfl, -, rfl⟩ | ⟨hij, he⟩
    · simp only at hps
      subst hps
      simp only [PrevOk] at hp
      subst hp
      rw [hctx]; simp [blk]
    · rw [hcx i hij]; exact hi.root i e he hev hps
  · intro i e q f he hev hps hf hfv hfg
    rcases hv i e he with ⟨rfl, -, rfl⟩ | ⟨hij, he'⟩
    · simp only at hps
      subst hps
      rcases hv q f hf with ⟨rfl, -, rfl⟩ | ⟨hqj, hf⟩
      · simp at hfg; omega
      · simp only [PrevOk] at hp
        rw [hctx, hcx q hqj, hp, take_blk]
    · rcases hv q f hf with ⟨rfl, -, rfl⟩ | ⟨hqj, hf'⟩
      · have := (hi.gens i e he').2; simp at hfg; omega
      · rw [hcx i hij, hcx q hqj]; exact hi.link i e q f he' hev hps hf' hfv hfg

theorem copies1_kv (B s : Nat) (toks : List Tok) :
    ∀ (ws : List (Nat × Nat)) (d : Dev), (ws.foldl (copy1 B s toks) d).kv = d.kv := by
  intro ws
  induction ws with
  | nil => intro d; rfl
  | cons w ws ih => intro d; rw [List.foldl_cons, ih]; rfl

/-- storeLoop keeps the invariant once the device copies its writes from
slot `s`, whose rows were computed from `toks`. -/
theorem storeLoop_spec {B : Nat} {pk : Pick} {toks : List Tok} {s : Nat} :
    ∀ (hs : List Nat) (b parent : Nat) (prev : Option Nat) (pinned : List Nat) (p : Pool) (d : Dev),
      p.Inv B d → PrevOk B d toks b prev → (b + hs.length) * B ≤ toks.length →
      own d.kv s toks ((b + hs.length) * B) →
      (storeLoop B pk toks p hs b parent prev pinned).1.Inv B
        ((storeLoop B pk toks p hs b parent prev pinned).2.foldl (copy1 B s toks) d) := by
  intro hs
  induction hs with
  | nil => intro b parent prev pinned p d hi _ _ _; exact hi
  | cons h hs ih =>
    intro b parent prev pinned p d hi hp hlen hown
    have hlen' : (b + 1 + hs.length) * B ≤ toks.length := by
      simp only [List.length_cons] at hlen; rwa [Nat.add_assoc, Nat.add_comm 1]
    have hown' : own d.kv s toks ((b + 1 + hs.length) * B) := by
      simp only [List.length_cons] at hown; rwa [Nat.add_assoc, Nat.add_comm 1]
    have hb : b * B + B ≤ (b + 1 + hs.length) * B := by
      have : (b + 1) * B ≤ (b + 1 + hs.length) * B := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.succ_mul] at this; omega
    cases hh : hit p h parent prev (blk B toks b) with
    | some i =>
      simp only [storeLoop, hh]
      obtain ⟨e, -, -, hc⟩ := hit_ctx hi hp hh
      exact ih (b + 1) h (some i) (i :: pinned) (p.touch i) d (hi.touch i)
        (by simp only [PrevOk]; rw [hc, Nat.succ_mul]) hlen' hown'
    | none =>
      simp only [storeLoop, hh]
      cases hj : pk.pick (p.drop h) pinned with
      | none => exact hi.drop h
      | some j =>
        simp only [List.foldl_cons]
        obtain ⟨hi', hp'⟩ := (hi.drop h).put (j := j) (h := h) (parent := parent)
          (show PrevOk B d toks b prev from hp) (own_mono hown' hb) (by omega)
        exact ih (b + 1) h (some j) (j :: pinned) _ _ hi' hp' hlen' hown'

/-- storeLoop with no writes keeps the invariant on the same device. -/
theorem storeLoop_nowrite {B : Nat} {pk : Pick} {toks : List Tok} :
    ∀ (hs : List Nat) (b parent : Nat) (prev : Option Nat) (pinned : List Nat) (p : Pool) (d : Dev),
      p.Inv B d → (storeLoop B pk toks p hs b parent prev pinned).2 = [] →
      (storeLoop B pk toks p hs b parent prev pinned).1.Inv B d := by
  intro hs
  induction hs with
  | nil => intro b parent prev pinned p d hi _; exact hi
  | cons h hs ih =>
    intro b parent prev pinned p d hi hw
    cases hh : hit p h parent prev (blk B toks b) with
    | some i =>
      simp only [storeLoop, hh] at hw ⊢
      exact ih (b + 1) h (some i) (i :: pinned) (p.touch i) d (hi.touch i) hw
    | none =>
      simp only [storeLoop, hh] at hw ⊢
      cases hj : pk.pick (p.drop h) pinned with
      | none => exact hi.drop h
      | some j => simp [hj] at hw

theorem storeBlocks_spec {B : Nat} {pk : Pick} {p : Pool} {d : Dev} {toks : List Tok} {s : Nat}
    (hashes : List Nat) (upTo : Nat) (hi : p.Inv B d) (hown : own d.kv s toks upTo)
    (h1 : 1 ≤ upTo) (h2 : upTo ≤ toks.length) :
    (storeBlocks B pk p toks hashes upTo).1.Inv B
      ((storeBlocks B pk p toks hashes upTo).2.foldl (copy1 B s toks) d) := by
  unfold storeBlocks
  split
  · exact hi
  · have hu : (if upTo = 0 ∨ toks.length < upTo then toks.length else upTo) = upTo := by
      simp only [ite_eq_right_iff]; omega
    simp only [hu]
    have hl : (0 + (hashes.take (upTo / B)).length) * B ≤ upTo := by
      simp only [List.length_take, Nat.zero_add]
      exact Nat.le_trans (Nat.mul_le_mul_right B (Nat.min_le_left _ _)) (Nat.div_mul_le_self _ _)
    exact storeLoop_spec _ 0 0 none [] p d hi rfl (by omega) (own_mono hown hl)

theorem storeBlocks_nowrite {B : Nat} {pk : Pick} {p : Pool} {d : Dev} {toks : List Tok}
    (hashes : List Nat) (upTo : Nat) (hi : p.Inv B d) (hw : (storeBlocks B pk p toks hashes upTo).2 = []) :
    (storeBlocks B pk p toks hashes upTo).1.Inv B d := by
  unfold storeBlocks at hw ⊢
  split
  · exact hi
  · rename_i hlt
    simp only [hlt, ite_false] at hw
    exact storeLoop_nowrite _ 0 0 none [] p d hi hw

/-- A reset pool, or a new one, has no valid entry. -/
theorem PoolInv.empty (B : Nat) (v : List Meta) (ng : Nat) (d : Dev)
    (hv : ∀ (i : Nat) (e : Meta), v[i]? = some e → e = ({} : Entry).meta) : PoolInv B v ng d := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i e he; rw [hv i e he]; simp [Entry.meta]
  · intro i e he hev; rw [hv i e he] at hev; simp [Entry.meta] at hev
  · intro i e he hev; rw [hv i e he] at hev; simp [Entry.meta] at hev
  · intro i e _ _ he hev; rw [hv i e he] at hev; simp [Entry.meta] at hev

theorem Pool.Inv.reset (B : Nat) (p : Pool) (d : Dev) : p.reset.Inv B d := by
  apply PoolInv.empty
  intro i e he
  simp only [Pool.reset, List.map_map, List.getElem?_map] at he
  cases h : p.slots[i]? <;> simp_all

theorem Pool.Inv.init (B n : Nat) (d : Dev) : ({ slots := List.replicate n {} } : Pool).Inv B d := by
  apply PoolInv.empty
  intro i e he
  simp only [List.map_replicate, List.getElem?_replicate] at he
  split at he <;> simp_all

end PrefixIsolation
