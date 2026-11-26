import PTXSync
import PTXSync.Publication
import PTXSync.AsyncCopy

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

def parseCopyStep : String → AsyncCopy.Step
  | "store" => .store
  | "shared-proxy-fence" => .sharedProxyFence
  | "bulk-copy" => .bulkCopy
  | "commit" => .commit
  | "full-wait" => .fullWait
  | _ => .unsupported

def asyncCopyFromArgs (args : List String) : Option AsyncCopy.Pattern := do
  match args with
  | oneCTA :: exclusive :: stored :: copied :: bytes :: wait :: steps =>
    return ⟨oneCTA == "yes", exclusive == "yes", stored, copied, ← bytes.toNat?,
      ← wait.toNat?, steps.map parseCopyStep⟩
  | _ => none

def main (args : List String) : IO Unit := do
  if let "async-copy" :: tail := args then
    let accepted := (asyncCopyFromArgs tail).any AsyncCopy.check
    IO.println (if accepted then "CHECKED" else "UNKNOWN")
    return
  if let "publication" :: tail := args then
    let accepted := (publicationFromArgs tail).any Publication.check
    IO.println (if accepted then "CHECKED" else "UNKNOWN")
    return

  match check (args.map parseStep) with
  | some arrivals => IO.println ("CHECKED " ++ String.intercalate " " (arrivals.map toString))
  | none => IO.println "UNKNOWN"
