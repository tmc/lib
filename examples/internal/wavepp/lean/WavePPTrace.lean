import WavePP.Reconcile
import WavePP.Model

/-!
`wavepptrace` executes differential test vectors for the WavePP Lean 4 model
so `../lean_tie_test.go` can compare Go and Lean decisions line for line.

Input commands (one per line):

    suffix NUM_TOKENS ENDPOINT BLOCK_SIZE
    maxreuse NUM_TOKENS BLOCK_SIZE
    reconcile_step E N S0 S1 ...
    reconcile BMAX E0 P KIND0 ARG0 KIND1 ARG1 ...
      where KIND is:
        cap K     -> fun e => Nat.min e K
        step K    -> fun e => if K == 0 then e else (e / K) * K
        dec       -> fun e => if e == 0 then 0 else e - 1
        id        -> fun e => e
    init BLOCK_SIZE P TOT0 FL0 TOT1 FL1 ...
    admit REQ_ID NUM_TOKENS NLIDS LID0 ...
    materialize REQ_ID STAGE
    cancel REQ_ID
    finish REQ_ID NLIDS LID0 ...
    evict_stage STAGE LID
    evict_tree LID
-/

open WavePP

def parseNat (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"bad nat {s}"

def parseNatList (ws : List String) : Except String (List Nat) :=
  ws.mapM parseNat

def parseCaps : Nat → List String → Except String (List (Nat × Nat))
  | 0, [] => .ok []
  | k + 1, tot :: fl :: rest => do
    let t ← parseNat tot
    let f ← parseNat fl
    return (t, f) :: (← parseCaps k rest)
  | _, _ => .error "bad stage caps"

def parseStageReport : List String → Except String (List (Nat → Nat))
  | [] => .ok []
  | "id" :: rest => return (fun e => e) :: (← parseStageReport rest)
  | "dec" :: rest => return (fun e => if e == 0 then 0 else e - 1) :: (← parseStageReport rest)
  | "cap" :: k :: rest => do
    let kv ← parseNat k
    return (fun e => Nat.min e kv) :: (← parseStageReport rest)
  | "step" :: k :: rest => do
    let kv ← parseNat k
    return (fun e => if kv == 0 then e else (e / kv) * kv) :: (← parseStageReport rest)
  | "stepcap" :: k :: c :: rest => do
    let kv ← parseNat k
    let cv ← parseNat c
    return (fun e => Nat.min cv (if kv == 0 then e else (e / kv) * kv)) :: (← parseStageReport rest)
  | w :: _ => .error s!"bad stage report kind {w}"

def renderStage (st : StageState) : String :=
  let cov := st.freeBlocks + (allVictims st.escrows).length
  s!"free={st.freeBlocks}/fesc={sumFreeEscrow st.escrows}/vesc={(allVictims st.escrows).length}/cached={st.cached.length}/cov={cov}"

def renderStages (σ : SystemState) : String :=
  " ".intercalate ((List.range σ.stages.length).map fun i =>
    match σ.stages[i]? with
    | none => ""
    | some st => s!"s{i}:{renderStage st}/adm={sumAdmittedSuffix σ.blockSize σ.reqs i}")

def execLine (σ : SystemState) (line : String) : Except String (SystemState × List String) := do
  match (line.splitOn " ").filter (· ≠ "") with
  | [] => return (σ, [])
  | ["suffix", toks, e, b] =>
    let res := suffixBlocks (← parseNat toks) (← parseNat e) (← parseNat b)
    return (σ, [s!"suffix {res}"])
  | ["maxreuse", toks, b] =>
    let res := maxReuseBlocks (← parseNat toks) (← parseNat b)
    return (σ, [s!"maxreuse {res}"])
  | "reconcile_step" :: e :: rest =>
    let (nxt, done) := reconcileStep (← parseNat e) (← parseNatList rest)
    let b := if done then "1" else "0"
    return (σ, [s!"reconcile_step {nxt} {b}"])
  | "reconcile" :: bMax :: e0 :: rest =>
    let fns ← parseStageReport rest
    let (eStar, rounds) := reconcile (← parseNat bMax) (← parseNat e0) (fun e => fns.map fun f => f e)
    return (σ, [s!"reconcile {eStar} {rounds}"])
  | "init" :: b :: p :: rest =>
    let bVal ← parseNat b
    let pVal ← parseNat p
    let caps ← parseCaps pVal rest
    let σ' := SystemState.init bVal caps
    return (σ', [s!"init {renderStages σ'}"])
  | "admit" :: id :: toks :: rest =>
    let idVal ← parseNat id
    let toksVal ← parseNat toks
    let lids ← parseNatList rest
    let (σ', res) := σ.admit idVal toksVal lids
    let line := match res with
      | none => s!"admit {idVal} reject {renderStages σ'}"
      | some o => s!"admit {idVal} ok e={o.endpoint} suf={o.suffixBlocks} r={o.rounds} {renderStages σ'}"
    return (σ', [line])
  | ["materialize", id, s] =>
    let idVal ← parseNat id
    let sVal ← parseNat s
    let (σ', ok) := σ.materializeStage idVal sVal
    let tag := if ok then "ok" else "fail"
    return (σ', [s!"materialize {idVal} {sVal} {tag} {renderStages σ'}"])
  | ["cancel", id] =>
    let idVal ← parseNat id
    let (σ', ok) := σ.cancel idVal
    let tag := if ok then "ok" else "fail"
    return (σ', [s!"cancel {idVal} {tag} {renderStages σ'}"])
  | "finish" :: id :: rest =>
    let idVal ← parseNat id
    let newLIDs ← parseNatList rest
    let (σ', ok) := σ.finish idVal newLIDs
    let tag := if ok then "ok" else "fail"
    return (σ', [s!"finish {idVal} {tag} {renderStages σ'}"])
  | ["evict_stage", s, lid] =>
    let sVal ← parseNat s
    let lidVal ← parseNat lid
    let (σ', ok) := σ.evictStage sVal lidVal
    let tag := if ok then "ok" else "fail"
    return (σ', [s!"evict_stage {sVal} {lidVal} {tag} {renderStages σ'}"])
  | ["evict_tree", lid] =>
    let lidVal ← parseNat lid
    let (σ', ok) := σ.evictTree lidVal
    let tag := if ok then "ok" else "fail"
    return (σ', [s!"evict_tree {lidVal} {tag} {renderStages σ'}"])
  | w :: _ => throw s!"unknown command {w}"

def main : IO UInt32 := do
  let input ← (← IO.getStdin).readToEnd
  let out ← IO.getStdout
  let mut σ := SystemState.init 4 []
  let mut lineNo := 0
  for line in input.splitOn "\n" do
    lineNo := lineNo + 1
    match execLine σ line with
    | .ok (σ', lines) =>
      σ := σ'
      for l in lines do out.putStrLn l
    | .error e =>
      IO.eprintln s!"wavepptrace: line {lineNo}: {e}"
      return 1
  return 0
