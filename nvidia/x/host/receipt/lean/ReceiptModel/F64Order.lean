import ReceiptModel.F64

/-!
# Order facts about `F64`

Transitivity of `lt` and `le`, by comparing finite values at a common
exponent.
-/

namespace ReceiptModel
namespace F64

theorem two_pow_pos (n : Nat) : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)

/-- Scaling `m * 2^(e-E)` to a lower exponent `E' ≤ E` multiplies it by
`2^(E-E')`. -/
theorem scale {m e E E' : Int} (h : E ≤ e) (h' : E' ≤ E) :
    m * 2 ^ (e - E').toNat = m * 2 ^ (e - E).toNat * 2 ^ (E - E').toNat := by
  have : (e - E').toNat = (e - E).toNat + (E - E').toNat := by omega
  rw [this, Int.pow_add, Int.mul_assoc]

/-- The value of `fin m e` at exponent `E`. -/
def at_ (m e E : Int) : Int := m * 2 ^ (e - E).toNat

theorem cmpFin_lt_iff {m₁ e₁ m₂ e₂ E : Int} (h₁ : E ≤ e₁) (h₂ : E ≤ e₂) :
    cmpFin m₁ e₁ m₂ e₂ = -1 ↔ at_ m₁ e₁ E < at_ m₂ e₂ E := by
  have hm : E ≤ min e₁ e₂ := by omega
  simp only [at_, scale (Int.min_le_left e₁ e₂) hm, scale (Int.min_le_right e₁ e₂) hm,
    Int.mul_lt_mul_right (two_pow_pos _), cmpFin]
  split <;> rename_i h
  · simp [h]
  · split <;> simp_all

theorem cmpFin_eq_iff {m₁ e₁ m₂ e₂ E : Int} (h₁ : E ≤ e₁) (h₂ : E ≤ e₂) :
    cmpFin m₁ e₁ m₂ e₂ = 0 ↔ at_ m₁ e₁ E = at_ m₂ e₂ E := by
  have hm : E ≤ min e₁ e₂ := by omega
  simp only [at_, scale (Int.min_le_left e₁ e₂) hm, scale (Int.min_le_right e₁ e₂) hm,
    Int.mul_eq_mul_right_iff (Int.ne_of_gt (two_pow_pos _)), cmpFin]
  split <;> rename_i h
  · simp only [Int.reduceNeg, Int.reduceEq, false_iff]; omega
  · split <;> simp_all

theorem lt_fin {m₁ e₁ m₂ e₂ E : Int} (h₁ : E ≤ e₁) (h₂ : E ≤ e₂) :
    lt (fin m₁ e₁) (fin m₂ e₂) = true ↔ at_ m₁ e₁ E < at_ m₂ e₂ E := by
  simp only [lt, beq_iff_eq]; exact cmpFin_lt_iff h₁ h₂

theorem eq_fin {m₁ e₁ m₂ e₂ E : Int} (h₁ : E ≤ e₁) (h₂ : E ≤ e₂) :
    eq (fin m₁ e₁) (fin m₂ e₂) = true ↔ at_ m₁ e₁ E = at_ m₂ e₂ E := by
  simp only [eq, beq_iff_eq]; exact cmpFin_eq_iff h₁ h₂

theorem le_fin {m₁ e₁ m₂ e₂ E : Int} (h₁ : E ≤ e₁) (h₂ : E ≤ e₂) :
    le (fin m₁ e₁) (fin m₂ e₂) = true ↔ at_ m₁ e₁ E ≤ at_ m₂ e₂ E := by
  simp only [le, Bool.or_eq_true, lt_fin h₁ h₂, eq_fin h₁ h₂]; omega

theorem lt_trans {x y z : F64} (h₁ : lt x y = true) (h₂ : lt y z = true) : lt x z = true := by
  cases x <;> cases y <;> cases z <;> simp_all [lt]
  rename_i m₁ e₁ m₂ e₂ m₃ e₃
  have a : min e₁ (min e₂ e₃) ≤ e₁ := by omega
  have b : min e₁ (min e₂ e₃) ≤ e₂ := by omega
  have c : min e₁ (min e₂ e₃) ≤ e₃ := by omega
  have := (cmpFin_lt_iff a b).mp h₁
  have := (cmpFin_lt_iff b c).mp h₂
  exact (cmpFin_lt_iff a c).mpr (by omega)

theorem le_trans {x y z : F64} (h₁ : le x y = true) (h₂ : le y z = true) : le x z = true := by
  cases x <;> cases y <;> cases z <;> simp_all [le, lt, eq]
  rename_i m₁ e₁ m₂ e₂ m₃ e₃
  have a : min e₁ (min e₂ e₃) ≤ e₁ := by omega
  have b : min e₁ (min e₂ e₃) ≤ e₂ := by omega
  have c : min e₁ (min e₂ e₃) ≤ e₃ := by omega
  rw [cmpFin_lt_iff a b, cmpFin_eq_iff a b] at h₁
  rw [cmpFin_lt_iff b c, cmpFin_eq_iff b c] at h₂
  rw [cmpFin_lt_iff a c, cmpFin_eq_iff a c]
  omega

end F64
end ReceiptModel
