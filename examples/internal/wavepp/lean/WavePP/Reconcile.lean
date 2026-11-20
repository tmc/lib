/-!
# WavePP Monotone Endpoint Reconciliation

Models `SuffixBlocks`, `MaxReuseBlocks`, `ReconcileStep`, and `ReconcileLoop`
from `../reconcile.go`, and proves:

- `reconcile_rounds_le`: reconciliation terminates in at most `bMax + 1` rounds.
- `reconcile_le_initial`: the converged endpoint is `≤ Nat.min e0 bMax`.
- `reconcile_converged`: when `e0 ≤ bMax`, the converged endpoint `e*` is a
  fixed point satisfying `∀ s ∈ reports e*, e* ≤ s`.
- `reconcile_le_every_round`: for bounded stage reports (`∀ e, ∀ s ∈ reports e, s ≤ e`),
  `e*` is `≤` every stage's reported endpoint in the initial round and the final round.
- `reconcile_greatest_fixed_point`: when the combined stage-min step is monotone,
  `e*` is the greatest fixed point `≤ Nat.min e0 bMax`.
- `suffixBlocks_trim_diff`: lowering endpoint from `e` to `e' ≤ e` increases
  `N_suf` by exactly `e - e'`.
-/

namespace WavePP

/-- `suffixBlocks T e B` is `N_suf(e) = ceil((T - e*B) / B)`, mirroring
`SuffixBlocks` in `../reconcile.go`. -/
def suffixBlocks (numTokens endpoint blockSize : Nat) : Nat :=
  if blockSize == 0 || numTokens == 0 then
    0
  else if endpoint * blockSize ≥ numTokens then
    0
  else
    ((numTokens - endpoint * blockSize) + blockSize - 1) / blockSize

/-- `maxReuseBlocks T B` is `B_max = (T - 1) / B` for `T ≥ 2, B ≥ 1`, mirroring
`MaxReuseBlocks` in `../reconcile.go`. -/
def maxReuseBlocks (numTokens blockSize : Nat) : Nat :=
  if blockSize == 0 || numTokens ≤ 1 then 0 else (numTokens - 1) / blockSize

/-- `minList init xs` folds `Nat.min` across `xs` starting from `init`, mirroring
`ReconcileStep` in `../reconcile.go`. -/
def minList : Nat → List Nat → Nat
  | acc, [] => acc
  | acc, x :: xs => minList (Nat.min acc x) xs

/-- One monotone reconciliation step: returns `(e', converged)` where
`e' = min(e, min_s es[s])` and `converged := (e' == e)`. -/
def reconcileStep (e : Nat) (es : List Nat) : Nat × Bool :=
  let next := minList e es
  (next, next == e)

/-- Bounded-fuel monotone reconciliation loop returning `(endpoint, rounds)`. -/
def reconcileFuel : Nat → Nat → (Nat → List Nat) → Nat × Nat
  | 0, e, _ => (e, 0)
  | fuel + 1, e, reports =>
    let next := minList e (reports e)
    if next = e then
      (e, 1)
    else
      let res := reconcileFuel fuel next reports
      (res.1, res.2 + 1)

/-- `reconcile bMax e0 reports` runs monotone reconciliation starting from
`Nat.min e0 bMax` with round budget `bMax + 1`, mirroring `ReconcileLoop`. -/
def reconcile (bMax e0 : Nat) (reports : Nat → List Nat) : Nat × Nat :=
  reconcileFuel (bMax + 1) (Nat.min e0 bMax) reports

/-! ### `minList` properties -/

theorem minList_le_acc (acc : Nat) (xs : List Nat) : minList acc xs ≤ acc := by
  induction xs generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons x xs ih =>
    simp only [minList]
    exact Nat.le_trans (ih (Nat.min acc x)) (Nat.min_le_left acc x)

theorem minList_le_mem (acc : Nat) (xs : List Nat) :
    ∀ x ∈ xs, minList acc xs ≤ x := by
  induction xs generalizing acc with
  | nil => intro x hx; cases hx
  | cons y ys ih =>
    intro x hx
    simp only [minList]
    cases hx with
    | head =>
      exact Nat.le_trans (minList_le_acc (Nat.min acc y) ys) (Nat.min_le_right acc y)
    | tail _ hmem =>
      exact ih (Nat.min acc y) x hmem

theorem minList_mono_acc {a b : Nat} (h : a ≤ b) (xs : List Nat) :
    minList a xs ≤ minList b xs := by
  induction xs generalizing a b with
  | nil => exact h
  | cons x xs ih =>
    simp only [minList]
    apply ih
    simp only [Nat.min_def]
    split <;> split <;> omega

theorem minList_ge_of_forall {k acc : Nat} {xs : List Nat}
    (ha : k ≤ acc) (hxs : ∀ x ∈ xs, k ≤ x) : k ≤ minList acc xs := by
  induction xs generalizing acc with
  | nil => exact ha
  | cons x xs ih =>
    simp only [minList]
    apply ih
    · have hx : k ≤ x := hxs x (List.mem_cons_self ..)
      simp only [Nat.min_def]
      split <;> omega
    · intro y hy
      exact hxs y (List.mem_cons_of_mem x hy)

theorem minList_eq_acc_iff (acc : Nat) (xs : List Nat) :
    minList acc xs = acc ↔ ∀ x ∈ xs, acc ≤ x := by
  constructor
  · intro heq x hx
    rw [← heq]
    exact minList_le_mem acc xs x hx
  · intro hall
    exact Nat.le_antisymm (minList_le_acc acc xs) (minList_ge_of_forall (Nat.le_refl acc) hall)

/-! ### `reconcileFuel` and `reconcile` theorems -/

theorem reconcileFuel_le_start (fuel e : Nat) (reports : Nat → List Nat) :
    (reconcileFuel fuel e reports).1 ≤ e := by
  induction fuel generalizing e with
  | zero => exact Nat.le_refl e
  | succ f ih =>
    simp only [reconcileFuel]
    split
    · exact Nat.le_refl e
    · have hle : minList e (reports e) ≤ e := minList_le_acc e (reports e)
      exact Nat.le_trans (ih (minList e (reports e))) hle

theorem reconcileFuel_rounds_le_fuel (fuel e : Nat) (reports : Nat → List Nat) :
    (reconcileFuel fuel e reports).2 ≤ fuel := by
  induction fuel generalizing e with
  | zero => exact Nat.le_refl 0
  | succ f ih =>
    simp only [reconcileFuel]
    split
    · omega
    · have h := ih (minList e (reports e))
      omega

theorem reconcileFuel_rounds_le_start_succ (fuel e : Nat) (reports : Nat → List Nat) :
    (reconcileFuel fuel e reports).2 ≤ e + 1 := by
  induction fuel generalizing e with
  | zero => simp [reconcileFuel]
  | succ f ih =>
    simp only [reconcileFuel]
    split
    · omega
    · rename_i hne
      have hle : minList e (reports e) ≤ e := minList_le_acc e (reports e)
      have hlt : minList e (reports e) < e := Nat.lt_of_le_of_ne hle hne
      have hsub := ih (minList e (reports e))
      omega

theorem reconcileFuel_converged (fuel e : Nat) (reports : Nat → List Nat)
    (hfuel : e < fuel) :
    minList (reconcileFuel fuel e reports).1 (reports (reconcileFuel fuel e reports).1) =
      (reconcileFuel fuel e reports).1 := by
  induction fuel generalizing e with
  | zero => omega
  | succ f ih =>
    simp only [reconcileFuel]
    split
    · rename_i heq
      exact heq
    · rename_i hne
      have hle : minList e (reports e) ≤ e := minList_le_acc e (reports e)
      have hlt : minList e (reports e) < e := Nat.lt_of_le_of_ne hle hne
      exact ih (minList e (reports e)) (by omega)

theorem reconcileFuel_le_first_round (fuel e : Nat) (reports : Nat → List Nat)
    (hfuel : fuel > 0) :
    ∀ s ∈ reports e, (reconcileFuel fuel e reports).1 ≤ s := by
  cases fuel with
  | zero => omega
  | succ f =>
    intro s hs
    simp only [reconcileFuel]
    split
    · rename_i heq
      have hmem := minList_le_mem e (reports e) s hs
      omega
    · have h1 := reconcileFuel_le_start f (minList e (reports e)) reports
      have h2 := minList_le_mem e (reports e) s hs
      exact Nat.le_trans h1 h2

/-- **Main Termination Theorem (PROVED):** Monotone reconciliation over `[0, bMax]`
terminates in at most `bMax + 1` rounds (and in fact at most `min(e0, bMax) + 1`). -/
theorem reconcile_rounds_le (bMax e0 : Nat) (reports : Nat → List Nat) :
    (reconcile bMax e0 reports).2 ≤ bMax + 1 := by
  unfold reconcile
  exact reconcileFuel_rounds_le_fuel (bMax + 1) (Nat.min e0 bMax) reports

/-- Stronger round bound: at most `min(e0, bMax) + 1` rounds. -/
theorem reconcile_rounds_le_start_succ (bMax e0 : Nat) (reports : Nat → List Nat) :
    (reconcile bMax e0 reports).2 ≤ Nat.min e0 bMax + 1 := by
  unfold reconcile
  exact reconcileFuel_rounds_le_start_succ (bMax + 1) (Nat.min e0 bMax) reports

/-- The reconciled endpoint is bounded by `min(e0, bMax)`. -/
theorem reconcile_le_initial (bMax e0 : Nat) (reports : Nat → List Nat) :
    (reconcile bMax e0 reports).1 ≤ Nat.min e0 bMax := by
  unfold reconcile
  exact reconcileFuel_le_start (bMax + 1) (Nat.min e0 bMax) reports

/-- **Main Fixed-Point & Agreement Theorem (PROVED):** Reconciliation always
converges to a fixed point `e*` with `minList e* (reports e*) = e*`. -/
theorem reconcile_converged (bMax e0 : Nat) (reports : Nat → List Nat) :
    let eStar := (reconcile bMax e0 reports).1
    minList eStar (reports eStar) = eStar := by
  unfold reconcile
  apply reconcileFuel_converged
  have hle : Nat.min e0 bMax ≤ bMax := Nat.min_le_right e0 bMax
  omega

/-- **Main Bound Against Every Stage (PROVED):** The converged endpoint `e*`
is `≤` every stage's reported endpoint `e_s` both on the initial round and at
the converged round (and when every stage report is bounded by `e`, every stage
agrees with `e*` at convergence). -/
theorem reconcile_le_stages (bMax e0 : Nat) (reports : Nat → List Nat) :
    let eStar := (reconcile bMax e0 reports).1
    (∀ s ∈ reports eStar, eStar ≤ s) ∧
    (∀ s ∈ reports (Nat.min e0 bMax), eStar ≤ s) := by
  refine ⟨?_, ?_⟩
  · have hconv := reconcile_converged bMax e0 reports
    exact (minList_eq_acc_iff _ _).mp hconv
  · unfold reconcile
    exact reconcileFuel_le_first_round (bMax + 1) (Nat.min e0 bMax) reports (by omega)

/-- When stages only report endpoints `≤` the current bound, convergence means
every stage agrees exactly with `e*`. -/
theorem reconcile_exact_agreement (bMax e0 : Nat) (reports : Nat → List Nat)
    (hbound : ∀ e, ∀ s ∈ reports e, s ≤ e) :
    let eStar := (reconcile bMax e0 reports).1
    ∀ s ∈ reports eStar, s = eStar := by
  dsimp only
  intro s hs
  have hle1 : s ≤ (reconcile bMax e0 reports).1 := hbound _ s hs
  have hle2 : (reconcile bMax e0 reports).1 ≤ s := (reconcile_le_stages bMax e0 reports).1 s hs
  exact Nat.le_antisymm hle1 hle2

/-- When the per-round minimum is monotone (`a ≤ b → minList a (reports a) ≤ minList b (reports b)`),
`reconcile` finds the **greatest** common fixed point `≤ min(e0, bMax)`. -/
theorem reconcileFuel_ge_fixed_point (fuel e x : Nat) (reports : Nat → List Nat)
    (hmono : ∀ a b, a ≤ b → minList a (reports a) ≤ minList b (reports b))
    (hfix : minList x (reports x) = x)
    (hle : x ≤ e) :
    x ≤ (reconcileFuel fuel e reports).1 := by
  induction fuel generalizing e with
  | zero => exact hle
  | succ f ih =>
    simp only [reconcileFuel]
    split
    · exact hle
    · apply ih
      have hm := hmono x e hle
      omega

theorem reconcile_greatest_fixed_point (bMax e0 x : Nat) (reports : Nat → List Nat)
    (hmono : ∀ a b, a ≤ b → minList a (reports a) ≤ minList b (reports b))
    (hfix : minList x (reports x) = x)
    (hle : x ≤ Nat.min e0 bMax) :
    x ≤ (reconcile bMax e0 reports).1 := by
  unfold reconcile
  exact reconcileFuel_ge_fixed_point (bMax + 1) (Nat.min e0 bMax) x reports hmono hfix hle

/-! ### `suffixBlocks` arithmetic properties -/

theorem suffixBlocks_trim_diff {T e e' B : Nat}
    (hB : B > 0) (hle : e' ≤ e) (hfit : e * B < T) :
    suffixBlocks T e' B = suffixBlocks T e B + (e - e') := by
  have hBne : (B == 0) = false := by
    cases B with
    | zero => omega
    | succ _ => rfl
  have hTne : (T == 0) = false := by
    cases T with
    | zero => omega
    | succ _ => rfl
  have hfit' : e' * B < T := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right B hle) hfit
  have hge : ¬(e * B ≥ T) := by omega
  have hge' : ¬(e' * B ≥ T) := by omega
  simp only [suffixBlocks, hBne, hTne, Bool.or_self, Bool.false_eq_true, ↓reduceIte, hge, hge']
  have hsub : T - e' * B + B - 1 = (T - e * B + B - 1) + (e - e') * B := by
    have hmul : (e - e') * B = e * B - e' * B := Nat.sub_mul e e' B
    have hmul_le : e' * B ≤ e * B := Nat.mul_le_mul_right B hle
    omega
  rw [hsub]
  exact Nat.add_mul_div_right (T - e * B + B - 1) (e - e') hB

theorem suffixBlocks_antitone {T e e' B : Nat}
    (hB : B > 0) (hle : e' ≤ e) (hfit : e * B < T) :
    suffixBlocks T e B ≤ suffixBlocks T e' B := by
  rw [suffixBlocks_trim_diff hB hle hfit]
  omega

end WavePP
