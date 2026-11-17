import ServeCert.KvOld

/-! `kvgen SEED N`: print N deterministic block-allocator traces for `kvtrace`.

Each trace starts with a `pool` line. The generator runs the pre-fix model
(`ServeCert.KvOld`) to choose arguments, so it can aim at shared prefixes,
retain-free-release, releases of table and free blocks, duplicate shared
blocks, pool exhaustion, over-release and appends across block boundaries.
It uses the pre-fix model so that `kvgen 1 40` still reproduces
`testdata/kv.trace`. -/

open ServeCert.KvOld

structure G where
  seed : UInt64
  out : Array String
  s : St
  nextId : Int
  retained : List Nat

def G.rand (g : G) (n : Nat) : Nat × G :=
  let x := g.seed * 6364136223846793005 + 1442695040888963407
  ((x >>> 33).toNat % (max n 1), { g with seed := x })

def G.pick {α} [Inhabited α] (g : G) (l : List α) : α × G :=
  let (i, g) := g.rand l.length
  (l[i]!, g)

def fmt (ws : List String) : String := " ".intercalate ws

def G.emit (g : G) (line : String) (op : Op) : G :=
  let (_, s') := step g.s op
  let ret := match op with
    | .retain bs => if (retain g.s bs).1 then g.retained ++ bs.map Int.toNat else g.retained
    | .release bs => if (release g.s bs).1 then g.retained.filter (fun b => !(bs.map Int.toNat).contains b) else g.retained
    | _ => g.retained
  { g with out := g.out.push line, s := s', retained := ret }

def G.seqIds (g : G) : List Int := g.s.seqs.map (·.id)

def G.someBlocks (g : G) : List Nat :=
  (g.s.seqs.flatMap (·.table)) ++ g.retained

def G.freshId (g : G) : Int × G := (g.nextId, { g with nextId := g.nextId + 1 })

def G.alloc (g : G) : G := Id.run do
  let (id, g) := g.freshId
  let (r, g) := g.rand 6
  let bs := g.s.bs
  let (tok, g) := g.rand (3 * bs + 3)
  let mut shared : List Nat := []
  let mut tokens := tok
  let mut g := g
  if r < 3 && !g.s.seqs.isEmpty then
    -- shared prefix of an existing table
    let (q, g') := g.pick g.s.seqs; g := g'
    let (k, g') := g.rand (q.table.length + 1); g := g'
    shared := q.table.take k
    let (extra, g') := g.rand (2 * bs); g := g'
    tokens := shared.length * bs + extra
    if r = 1 && !shared.isEmpty then
      shared := shared ++ [shared.head!]   -- duplicate shared block
      tokens := shared.length * bs + extra
  else if r = 3 then
    -- a free or out-of-range block as shared
    let (b, g') := g.rand (g.s.total + 2); g := g'
    shared := [b]
    tokens := bs + tok
  else if r = 4 then
    -- ask for more than the pool holds
    tokens := (g.s.freeRev.length + 1) * bs
  let line := fmt (["alloc", toString id, toString tokens] ++ shared.map toString)
  return g.emit line (.alloc id tokens (shared.map Int.ofNat))

def G.blockList (g : G) (n : Nat) : List Nat × G := Id.run do
  let mut g := g
  let mut l := []
  for _ in [0:n] do
    let (r, g') := g.rand 4; g := g'
    if r = 0 || g.someBlocks.isEmpty then
      let (b, g') := g.rand (g.s.total + 1); g := g'
      l := l ++ [b]
    else
      let (b, g') := g.pick g.someBlocks; g := g'
      l := l ++ [b]
  return (l, g)

def G.op (g : G) : G := Id.run do
  let (r, g) := g.rand 20
  let mut g := g
  if r < 5 || g.s.seqs.isEmpty then
    return g.alloc
  else if r < 9 then
    let (id, g') := g.pick g.seqIds; g := g'
    let (k, g') := g.rand (2 * g.s.bs + 1); g := g'
    for _ in [0:k+1] do
      g := g.emit s!"append {id}" (.append id)
    return g
  else if r < 11 then
    let (m, g') := g.rand 5; g := g'
    let id := if m = 0 then g.nextId + 100 else (g.pick g.seqIds).1
    return g.emit s!"free {id}" (.free id)
  else if r < 14 then
    -- retain blocks of a table, free it, release them
    let (q, g') := g.pick g.s.seqs; g := g'
    let (k, g') := g.rand (q.table.length + 1); g := g'
    let bs := q.table.take (k + 1)
    g := g.emit (fmt ("retain" :: bs.map toString)) (.retain (bs.map Int.ofNat))
    g := g.emit s!"free {q.id}" (.free q.id)
    let (m, g') := g.rand 3; g := g'
    let rel := if m = 0 then bs ++ bs.take 1 else bs
    return g.emit (fmt ("release" :: rel.map toString)) (.release (rel.map Int.ofNat))
  else if r < 16 then
    let (n, g') := g.rand 3; g := g'
    let (bs, g') := g.blockList (n + 1); g := g'
    return g.emit (fmt ("retain" :: bs.map toString)) (.retain (bs.map Int.ofNat))
  else
    let (n, g') := g.rand 4; g := g'
    let (bs, g') := g.blockList (n + 1); g := g'
    let (m, g') := g.rand 4; g := g'
    let bs := if m = 0 then bs ++ bs else bs
    return g.emit (fmt ("release" :: bs.map toString)) (.release (bs.map Int.ofNat))

def G.trace (g : G) : G := Id.run do
  let (bi, g) := g.rand 3
  let bs := [1, 2, 4][bi]!
  let (t, g) := g.rand 9
  let total := t + 2
  let (n, g) := g.rand 31
  let mut g := { g with s := init bs total, nextId := 1, retained := [],
                        out := g.out.push s!"pool {bs} {total}" }
  let start := g.out.size
  while g.out.size - start < n + 30 do
    g := g.op
  return g

def main (args : List String) : IO UInt32 := do
  match args with
  | [seed, n] =>
    match seed.toNat?, n.toNat? with
    | some seed, some n =>
      let mut g : G := { seed := seed.toUInt64, out := #[], s := init 1 0, nextId := 1, retained := [] }
      for i in [0:n] do
        g := { g with out := g.out.push s!"# trace {i}" }
        g := g.trace
      for l in g.out do
        IO.println l
      return 0
    | _, _ => IO.eprintln "usage: kvgen SEED N"; return 2
  | _ => IO.eprintln "usage: kvgen SEED N"; return 2
