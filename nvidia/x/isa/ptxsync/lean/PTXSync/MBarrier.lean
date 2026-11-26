namespace PTXSync.MBarrier

inductive Opcode where
  | initialize
  | arrive
  | test
  | invalidate
  | unsupported
  deriving DecidableEq

/-- Register names identify the opaque token in the projected path.
No layout or bit representation of the token is assumed. -/
structure Pattern where
  oneThread : Bool
  initialized : String
  expected : Nat
  arrived : String
  issuedToken : String
  tested : String
  readToken : String
  opcodes : List Opcode

def requiredOpcodes : List Opcode := [.initialize, .arrive, .test]

def check (p : Pattern) : Bool :=
  p.oneThread && p.expected == 1 && p.initialized == p.arrived &&
  p.initialized == p.tested && p.issuedToken == p.readToken &&
  p.opcodes == requiredOpcodes

inductive State where
  | fresh
  | ready (object : String)
  | arrived (object token : String)
  | tested (object : String)

inductive Event where
  | initialize (object : String) (count : Nat)
  | arrive (object token : String)
  | test (object token : String)

/-- One arrival consumes the single expected arrival. Only the arrival
token from this object's current modeled lifetime can be tested. -/
inductive Transition : State → Event → State → Prop where
  | initialize : Transition .fresh (.initialize obj 1) (.ready obj)
  | arrive : Transition (.ready obj) (.arrive obj token) (.arrived obj token)
  | test : Transition (.arrived obj token) (.test obj token) (.tested obj)

inductive Execute : State → List Event → State → Prop where
  | done : Execute state [] state
  | next : Transition start event middle → Execute middle rest final →
      Execute start (event :: rest) final

def events (p : Pattern) : List Event :=
  [.initialize p.initialized p.expected, .arrive p.arrived p.issuedToken,
    .test p.tested p.readToken]

theorem checked_lifetime (p : Pattern) (h : check p = true) :
    p.oneThread = true ∧ p.opcodes = requiredOpcodes ∧
      Execute .fresh (events p) (.tested p.initialized) := by
  simp [check, and_assoc] at h
  rcases h with ⟨thread, count, arrived, tested, token, ops⟩
  refine ⟨thread, ops, ?_⟩
  simp only [events, count, ← arrived, ← tested, ← token]
  exact .next .initialize (.next .arrive (.next .test .done))

end PTXSync.MBarrier
