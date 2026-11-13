import ServeCert.Ctx

/-! `ctxtrace`: run a single-context trace from stdin through the model.

Input, one step per line: `acquire`, `release`, `Release` (one attempt).
A `ctx` line resets to a fresh context and prints nothing. Lines starting
with `#` and blank lines are skipped. A `release` with no user is refused. -/

open ServeCert.Ctx

def render (o : Out) (c : Ctx) : String :=
  let o := match o with | .ok => "ok" | .fail => "fail" | .wait => "wait"
  s!"{o} users={c.users} released={if c.released then 1 else 0} destroys={c.destroys}"

partial def loop (h out : IO.FS.Stream) (c : Ctx) (n : Nat) : IO UInt32 := do
  let line ← h.getLine
  if line.isEmpty then return 0
  let l := line.trimAscii.toString
  if l.isEmpty || l.startsWith "#" then return ← loop h out c (n + 1)
  let r : Option (Out × Ctx) := match l with
    | "acquire" => some (acquire c)
    | "release" => if c.users = 0 then none else some (.ok, release c)
    | "Release" => some (releaseAttempt c)
    | "ctx" => some (.ok, Ctx.init)
    | _ => none
  match r with
  | none => IO.eprintln s!"ctxtrace: line {n}: invalid step {l.quote}"; return 2
  | some (o, c') =>
    if l != "ctx" then out.putStrLn (render o c')
    loop h out c' (n + 1)

def main : IO UInt32 := do
  loop (← IO.getStdin) (← IO.getStdout) Ctx.init 1
