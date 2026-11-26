import PTXSync
import PTXSync.Publication

open PTXSync

def parseStep (arg : String) : Step :=
  if arg == "step" then .localStep
  else match arg.toNat? with
    | some id => .barrier id
    | none => .unsupported

def publicationFromArgs (args : List String) : Option Publication.Pattern := do
  match args with
  | [payload, flag, releaseOp, releaseScope, published, acquireScope,
      acquiredFlag, acquiredRegister, compareRegister, compared, predicate,
      readGuard, guardPredicate, readPayload] =>
    return ⟨payload, flag, releaseOp, releaseScope, ← published.toNat?,
      acquireScope, acquiredFlag, acquiredRegister, compareRegister, ← compared.toNat?,
      predicate, readGuard, guardPredicate, readPayload⟩
  | _ => none

def main (args : List String) : IO Unit := do
  if let "publication" :: tail := args then
    let accepted := (publicationFromArgs tail).any Publication.check
    IO.println (if accepted then "CHECKED" else "UNKNOWN")
    return

  match check (args.map parseStep) with
  | some arrivals => IO.println ("CHECKED " ++ String.intercalate " " (arrivals.map toString))
  | none => IO.println "UNKNOWN"
