namespace PTXSync.Publication

/-- A projection of the two fixed-shape instruction paths. CFG, concrete
object extents, and register typing are checked outside this model. -/
structure Pattern where
  payload : String
  flag : String
  releaseOp : String
  releaseScope : String
  published : Nat
  acquireScope : String
  acquiredFlag : String
  acquiredRegister : String
  compareRegister : String
  compared : Nat
  predicate : String
  readGuard : String
  guardPredicate : String
  readPayload : String

/-- The dataflow and ordering obligations for a one-shot publication. -/
def Obligations (p : Pattern) : Prop :=
  p.payload ≠ p.flag ∧
  (p.releaseOp = "store" ∨ p.releaseOp = "exchange" ∨
    p.releaseOp = "acq-rel-exchange") ∧
  p.releaseScope = "gpu" ∧ p.published = 1 ∧
  p.acquireScope = "gpu" ∧ p.acquiredFlag = p.flag ∧
  p.compareRegister = p.acquiredRegister ∧ p.compared = 1 ∧
  p.readGuard = "positive" ∧ p.guardPredicate = p.predicate ∧
  p.readPayload = p.payload

def check (p : Pattern) : Bool :=
  p.payload != p.flag &&
  (p.releaseOp == "store" || p.releaseOp == "exchange" ||
    p.releaseOp == "acq-rel-exchange") &&
  p.releaseScope == "gpu" && p.published == 1 &&
  p.acquireScope == "gpu" && p.acquiredFlag == p.flag &&
  p.compareRegister == p.acquiredRegister && p.compared == 1 &&
  p.readGuard == "positive" && p.guardPredicate == p.predicate &&
  p.readPayload == p.payload

theorem check_obligations (p : Pattern) : check p = true ↔ Obligations p := by
  simp [check, Obligations, and_assoc, or_assoc]

/-- The caller stipulates one initially zero flag, one publisher and one
subscriber, and no other writes. The exhaustive origins are then the
initial zero or the supported publication store/exchange. -/
inductive Origin where
  | initial
  | publication

def flagValue (p : Pattern) : Origin → Nat
  | .initial => 0
  | .publication => p.published

/-- If the positively guarded load runs, its acquire observed the
publication. Applying release/acquire ordering to that read-from edge
is a premise supplied by the PTX ISA, outside this abstract model. -/
theorem guarded_read_origin (p : Pattern) (origin : Origin)
    (checked : check p = true) (guard : flagValue p origin = p.compared) :
    origin = .publication := by
  have h := (check_obligations p).mp checked
  rcases h with ⟨_, _, _, _, _, _, _, compared, _, _, _⟩
  cases origin with
  | initial => simp [flagValue, compared] at guard
  | publication => rfl

end PTXSync.Publication
