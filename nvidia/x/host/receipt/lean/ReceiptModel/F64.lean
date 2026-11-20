/-!
# Exact IEEE 754 binary64 values

Go passes every `float64` to the model as its bit pattern
(`math.Float64bits`). `F64.ofBits` decodes it exactly: a finite value is
`m * 2^e` with `m e : Int`, so comparisons are decided by the kernel over
`Int`, with no `Float` and no native code.

The comparisons follow IEEE 754 as Go implements `<`, `<=`, `>` , `>=` and
`==` on `float64`: any comparison with NaN is false, and `-0 == +0`.
-/

namespace ReceiptModel

inductive F64 where
  | nan
  | posInf
  | negInf
  /-- The finite value `m * 2^e`. -/
  | fin (m : Int) (e : Int)
  deriving Repr, DecidableEq, Inhabited

namespace F64

/-- Decode a binary64 bit pattern. -/
def ofBits (b : Nat) : F64 :=
  let frac : Nat := b % 2 ^ 52
  let exp : Nat := (b / 2 ^ 52) % 2 ^ 11
  let neg : Bool := (b / 2 ^ 63) % 2 == 1
  if exp == 2047 then
    if frac == 0 then (if neg then negInf else posInf) else nan
  else
    let mag : Nat := if exp == 0 then frac else frac + 2 ^ 52
    let e : Int := if exp == 0 then -1074 else (exp : Int) - 1075
    fin (if neg then -(mag : Int) else mag) e

/-- Compare two finite values exactly: `-1`, `0` or `1`. -/
def cmpFin (m₁ e₁ m₂ e₂ : Int) : Int :=
  let e := min e₁ e₂
  let a := m₁ * 2 ^ (e₁ - e).toNat
  let b := m₂ * 2 ^ (e₂ - e).toNat
  if a < b then -1 else if a == b then 0 else 1

/-- Go `x < y`. -/
def lt : F64 → F64 → Bool
  | nan, _ | _, nan => false
  | negInf, negInf => false
  | negInf, _ => true
  | _, negInf => false
  | posInf, _ => false
  | fin _ _, posInf => true
  | fin m₁ e₁, fin m₂ e₂ => cmpFin m₁ e₁ m₂ e₂ == -1

/-- Go `x == y`. -/
def eq : F64 → F64 → Bool
  | nan, _ | _, nan => false
  | posInf, posInf | negInf, negInf => true
  | fin m₁ e₁, fin m₂ e₂ => cmpFin m₁ e₁ m₂ e₂ == 0
  | _, _ => false

/-- Go `x <= y`. -/
def le (x y : F64) : Bool := lt x y || eq x y

def isNaN : F64 → Bool
  | nan => true
  | _ => false

def isInf : F64 → Bool
  | posInf | negInf => true
  | _ => false

def zero : F64 := fin 0 0

def one : F64 := fin 1 0

/-- `isFinitePositive` in validate.go. -/
def finitePos (x : F64) : Bool := !x.isNaN && !x.isInf && lt zero x

/-- `isFiniteNonNegative` in validate.go. -/
def finiteNonNeg (x : F64) : Bool := !x.isNaN && !x.isInf && le zero x

end F64
end ReceiptModel
