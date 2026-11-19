import PrefixIsolation.Model

/-!
`prefixtrace` runs a trace through the host model and prints what it
decided, in the format TestPrefixIsolationModel in ../prefix_isolation_test.go
prints for the Go code. Flags select the variants: `-trust` (the reuse
mutant), `-inflate` (the counter mutant), `-noflushreset` (a failed store
flush leaves the pool as the Go code does).

Input, one event per line:

    init NSLOTS CAPACITY
    admit ID ENABLED NTOKENS TOKEN... NHASHES HASH...
    step OUTCOME (P ID K ENABLED COMMIT | D ID TOKEN)...
    release ID
    cancel ID
    resetslots
-/

open PrefixIsolation

def bit (b : Bool) : String := if b then "1" else "0"

def joinNat (l : List Nat) : String := ",".intercalate (l.map toString)

def ledger (s : Slots) : String :=
  s!"ledger clock={s.clock} " ++ " ".intercalate (s.slots.map fun e => s!"{e.validLen}/{e.lastUsed}")

def counters (c : Counters) : String := s!"ctr {c.hits} {c.total} {c.hitPrompts} {c.missPrompts}"

def planLine (pl : Plan) : String :=
  let base := s!"plan {pl.id} slot={pl.slot} start={pl.start} k={pl.k} first={bit pl.isFirst} last={bit pl.last}"
  match pl.prep with
  | none => base
  | some p => base ++ s!" cached={p.cached} pool={bit p.usePool} hits={p.hits} blocks={joinNat p.blocks}"

def storeLine (st : Store) : String :=
  s!"store {st.slot} " ++ " ".intercalate (st.writes.map fun (b, p) => s!"{b}:{p}")

def parseNat (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"bad number {s}"

def parseInt (s : String) : Except String Int :=
  match s.toInt? with
  | some n => .ok n
  | none => .error s!"bad integer {s}"

def parseBool (s : String) : Except String Bool :=
  match s with
  | "0" => .ok false
  | "1" => .ok true
  | _ => .error s!"bad flag {s}"

/-- `counted f ws` parses a count followed by that many words. -/
def counted {α} (f : String → Except String α) : List String → Except String (List α × List String)
  | [] => .error "missing count"
  | n :: rest => do
    let n ← parseNat n
    if rest.length < n then throw "short list"
    let xs ← (rest.take n).mapM f
    return (xs, rest.drop n)

def parseOutcome : String → Except String Outcome
  | "ok" => .ok .ok
  | "failRestore" => .ok .failRestore
  | "failCompute" => .ok .failCompute
  | "failStore" => .ok .failStore
  | "failAfter" => .ok .failAfter
  | s => .error s!"bad outcome {s}"

partial def parseParts : List String → Except String (List Part)
  | [] => .ok []
  | "P" :: id :: k :: en :: cm :: rest => do
    let p := Part.prompt (← parseNat id) (← parseNat k) (← parseBool en) (← parseBool cm)
    return p :: (← parseParts rest)
  | "D" :: id :: tok :: rest => do
    let p := Part.decode (← parseNat id) (← parseInt tok)
    return p :: (← parseParts rest)
  | w :: _ => .error s!"bad part {w}"

/-- `exec` applies one event line to the host and returns its output lines. -/
def exec (cfg : Config) (h : Host) (line : String) : Except String (Host × List String) := do
  match (line.splitOn " ").filter (· ≠ "") with
  | [] => return (h, [])
  | ["init", n, c] => return (Host.init (← parseNat n) (← parseNat c), [])
  | "admit" :: id :: en :: rest =>
    let id ← parseNat id
    let (toks, rest) ← counted parseInt rest
    let (hashes, _) ← counted parseNat rest
    let (h, r) := h.admit cfg id toks hashes (← parseBool en)
    return (h, [match r with
      | some (slot, m) => s!"admit {id} {slot} {m}"
      | none => s!"admit {id} none"])
  | "step" :: out :: parts =>
    let (h, pls, sts) := h.stepParts cfg (← parseParts parts) (← parseOutcome out)
    return (h, pls.map planLine ++ sts.map storeLine ++
      [ledger h.slots, s!"pool entries={h.pool.byHash.length}", counters h.ctr])
  | ["release", id] => return (h.release (← parseNat id), [])
  | ["cancel", id] => return (h.cancel (← parseNat id), [])
  | ["resetslots"] => return ({ h with slots := h.slots.reset }, [])
  | w :: _ => throw s!"bad event {w}"

def main (args : List String) : IO UInt32 := do
  let cfg : Config := { trust := args.contains "-trust", inflate := args.contains "-inflate",
                        flushReset := !args.contains "-noflushreset" }
  let input ← (← IO.getStdin).readToEnd
  let out ← IO.getStdout
  let mut h := Host.init 0 0
  let mut n := 0
  for line in input.splitOn "\n" do
    n := n + 1
    match exec cfg h line with
    | .ok (h', lines) =>
      h := h'
      for l in lines do out.putStrLn l
    | .error e =>
      IO.eprintln s!"prefixtrace: line {n}: {e}"
      return 1
  return 0
