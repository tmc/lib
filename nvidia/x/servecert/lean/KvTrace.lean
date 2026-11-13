import ServeCert.Kv

/-! `kvtrace`: run a block-allocator trace from stdin through the model.

Input, one op per line: `pool BS TOTAL` (resets the state, prints nothing),
`alloc SEQ TOKENS [B...]`, `append SEQ`, `free SEQ`, `retain B...`,
`release B...`. Lines starting with `#` and blank lines are skipped. -/

open ServeCert.Kv

def render (ok : Bool) (s : St) : String :=
  let hs := (List.range s.total).map fun b => toString (s.holders b)
  let seqs := s.seqs.mergeSort (fun a b => a.id ≤ b.id)
  let tbl := seqs.map fun q => s!"{q.id}:" ++ ",".intercalate (q.table.map toString)
  s!"{if ok then "ok" else "err"} holders={",".intercalate hs} nfree={s.freeRev.length} tables={";".intercalate tbl}"

def parseInts (ws : List String) : Option (List Int) :=
  ws.mapM String.toInt?

def parseOp : List String → Option Op
  | ["append", q] => return .append (← q.toInt?)
  | ["free", q] => return .free (← q.toInt?)
  | "alloc" :: q :: t :: sh => return .alloc (← q.toInt?) (← t.toInt?) (← parseInts sh)
  | "retain" :: bs => return .retain (← parseInts bs)
  | "release" :: bs => return .release (← parseInts bs)
  | _ => none

partial def loop (h : IO.FS.Stream) (out : IO.FS.Stream) (st : Option St) (n : Nat) : IO UInt32 := do
  let line ← h.getLine
  if line.isEmpty then return 0
  let l := line.trimAscii.toString
  if l.isEmpty || l.startsWith "#" then return ← loop h out st (n + 1)
  let ws := (l.splitOn " ").filter (· ≠ "")
  match ws with
  | ["pool", b, t] =>
    match b.toNat?, t.toNat? with
    | some b, some t =>
      if b = 0 then
        IO.eprintln s!"kvtrace: line {n}: block size must be positive"; return 2
      loop h out (some (init b t)) (n + 1)
    | _, _ => IO.eprintln s!"kvtrace: line {n}: bad pool line"; return 2
  | _ =>
    match st, parseOp ws with
    | some s, some op =>
      let (ok, s') := step s op
      out.putStrLn (render ok s')
      loop h out (some s') (n + 1)
    | none, _ => IO.eprintln s!"kvtrace: line {n}: op before pool line"; return 2
    | _, none => IO.eprintln s!"kvtrace: line {n}: cannot parse {l.quote}"; return 2

def main : IO UInt32 := do
  loop (← IO.getStdin) (← IO.getStdout) none 1
