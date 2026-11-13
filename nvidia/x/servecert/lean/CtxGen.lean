import ServeCert.Ctx

/-! `ctxgen SEED N`: print N deterministic single-context traces for
`ctxtrace`, each starting with a `ctx` line. Every `release` matches an
earlier successful `acquire`. -/

open ServeCert.Ctx

def lcg (x : UInt64) : UInt64 := x * 6364136223846793005 + 1442695040888963407

def main (args : List String) : IO UInt32 := do
  let some (seed, n) := (match args with
      | [a, b] => do return (← a.toNat?, ← b.toNat?)
      | _ => none)
    | IO.eprintln "usage: ctxgen SEED N"; return 2
  let mut x := seed.toUInt64
  for i in [0:n] do
    IO.println s!"# trace {i}"
    IO.println "ctx"
    let mut c := Ctx.init
    x := lcg x
    let len := 10 + (x >>> 33).toNat % 21
    for _ in [0:len] do
      x := lcg x
      let r := (x >>> 33).toNat % 10
      let stepName :=
        if r < 4 then "acquire"
        else if r < 7 && 0 < c.users then "release"
        else if r < 9 && 0 < c.users then "Release"
        else if r = 9 then "Release"
        else "acquire"
      IO.println stepName
      c := match stepName with
        | "acquire" => (acquire c).2
        | "release" => release c
        | _ => (releaseAttempt c).2
  return 0
