/-!
# Model of cuda.Context's use count

A hand model of `acquire`, `release` and `Release` in nvidia/x/cuda/context.go
after 406668ecd, and of the RWMutex version it replaced. Each critical section
under `mu` is one atomic step. Destroying the context always succeeds here:
the error paths of `PrimaryCtxRelease` and `Close` are out of scope.

Threads run user programs (`Prog`): `run body` is `Context.Run` with `body`
as its callback, and `Release` is `Context.Release`. A thread's state is the
list of instructions it has left (`Instr`); `rel` is the deferred `release`
that a successful acquire pushes after the body.
-/

namespace ServeCert.Ctx

/-- The fields `mu` guards (`drained` is only a wakeup and is not modeled). -/
structure Ctx where
  users : Nat
  released : Bool
  destroys : Nat
  deriving Repr, DecidableEq

def Ctx.init : Ctx := { users := 0, released := false, destroys := 0 }

inductive Out where
  | ok | fail | wait
  deriving Repr, DecidableEq

/-- `acquire`: fail if released, else one more user. -/
def acquire (c : Ctx) : Out × Ctx :=
  if c.released then (.fail, c) else (.ok, { c with users := c.users + 1 })

/-- `release`: one user fewer. -/
def release (c : Ctx) : Ctx :=
  { c with users := c.users - 1 }

/-- One pass of `Release` holding `mu`: wait while there are users; otherwise
destroy unless already released. -/
def releaseAttempt (c : Ctx) : Out × Ctx :=
  if 0 < c.users then (.wait, c)
  else if c.released then (.ok, c)
  else (.ok, { c with released := true, destroys := c.destroys + 1 })

inductive Prog where
  | run (body : List Prog)
  | Release

inductive Instr where
  | run (body : List Prog)
  | rel
  | Release

def Prog.toInstr : Prog → Instr
  | .run b => .run b
  | .Release => .Release

inductive Label where
  | acqOk | acqFail | rel | destroy | noop
  deriving Repr, DecidableEq

/-- One atomic step of a thread, or `none` if it is finished or waiting. -/
def stepThread (c : Ctx) : List Instr → Option (Label × Ctx × List Instr)
  | [] => none
  | .run body :: k =>
    match acquire c with
    | (.ok, c') => some (.acqOk, c', body.map Prog.toInstr ++ .rel :: k)
    | (_, c') => some (.acqFail, c', k)
  | .rel :: k => some (.rel, release c, k)
  | .Release :: k =>
    match releaseAttempt c with
    | (.wait, _) => none
    | (_, c') => some (if c.released then .noop else .destroy, c', k)

structure Sys where
  ctx : Ctx
  th : List (List Instr)

def Sys.init (ps : List (List Prog)) : Sys :=
  { ctx := Ctx.init, th := ps.map (·.map Prog.toInstr) }

/-- Interleaving: any thread that can step does. -/
inductive Step : Sys → Label → Sys → Prop where
  | mk (s : Sys) (i : Nat) (h : i < s.th.length) (l : Label) (c : Ctx) (k : List Instr)
      (e : stepThread s.ctx s.th[i] = some (l, c, k)) :
      Step s l { ctx := c, th := s.th.set i k }

inductive Reach (s0 : Sys) : Sys → Prop where
  | refl : Reach s0 s0
  | tail {s l s'} : Reach s0 s → Step s l s' → Reach s0 s'

def Sys.done (s : Sys) : Prop := ∀ t ∈ s.th, t = []

/-! ## The pre-406668ecd model: `mu sync.RWMutex`

`Run` held the read lock for the whole callback and `Release` took the write
lock. Go's `Lock` first marks a writer pending, which blocks new `RLock`s,
then waits for the readers to leave. -/

structure OCtx where
  readers : Nat
  pending : Bool
  released : Bool
  destroys : Nat
  deriving Repr, DecidableEq

inductive OInstr where
  | run (body : List Prog)
  | runlock
  | Release
  | lockWait

def Prog.toOInstr : Prog → OInstr
  | .run b => .run b
  | .Release => .Release

def ostepThread (c : OCtx) : List OInstr → Option (OCtx × List OInstr)
  | [] => none
  | .run body :: k =>
    -- The released check runs under the read lock.
    if c.pending then none -- RLock blocks while a writer is pending
    else if c.released then some (c, k)
    else some ({ c with readers := c.readers + 1 }, body.map Prog.toOInstr ++ .runlock :: k)
  | .runlock :: k => some ({ c with readers := c.readers - 1 }, k)
  | .Release :: k =>
    -- Lock: take the writer slot and mark a writer pending.
    if c.pending then none else some ({ c with pending := true }, .lockWait :: k)
  | .lockWait :: k =>
    -- Lock returns once the readers drain; the critical section and Unlock follow.
    if 0 < c.readers then none
    else if c.released then some ({ c with pending := false }, k)
    else some ({ c with pending := false, released := true, destroys := c.destroys + 1 }, k)

structure OSys where
  ctx : OCtx
  th : List (List OInstr)

def OSys.init (ps : List (List Prog)) : OSys :=
  { ctx := { readers := 0, pending := false, released := false, destroys := 0 },
    th := ps.map (·.map Prog.toOInstr) }

inductive OStep : OSys → OSys → Prop where
  | mk (s : OSys) (i : Nat) (h : i < s.th.length) (c : OCtx) (k : List OInstr)
      (e : ostepThread s.ctx s.th[i] = some (c, k)) :
      OStep s { ctx := c, th := s.th.set i k }

inductive OReach (s0 : OSys) : OSys → Prop where
  | refl : OReach s0 s0
  | tail {s s'} : OReach s0 s → OStep s s' → OReach s0 s'

end ServeCert.Ctx
