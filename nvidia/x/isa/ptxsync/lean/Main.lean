import PTXSync
import PTXSync.Publication
import PTXSync.AsyncCopy
import PTXSync.MBarrier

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

def parseMBarrierOpcode : String → MBarrier.Opcode
  | "initialize" => .initialize
  | "arrive" => .arrive
  | "test" => .test
  | "invalidate" => .invalidate
  | _ => .unsupported

def mbarrierFromArgs (args : List String) : Option MBarrier.Pattern := do
  match args with
  | oneThread :: initialized :: expected :: arrived :: issued :: tested :: read :: ops =>
    return ⟨oneThread == "yes", initialized, ← expected.toNat?, arrived, issued,
      tested, read, ops.map parseMBarrierOpcode⟩
  | _ => none

def main (args : List String) : IO Unit := do
  if let "mbarrier" :: tail := args then
    let accepted := (mbarrierFromArgs tail).any MBarrier.check
    IO.println (if accepted then "CHECKED" else "UNKNOWN")
    return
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
