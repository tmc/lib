/-!
# Model of cudakv.BlockAllocator

A hand model of `BlockAllocator` in nvidia/x/cudakv/blocks.go: `AllocSequence`,
`AppendToken`, `FreeSequence`, `Retain`, `Release`, `take` and `drop`.

Representation choices, each exact for the modeled operations:

* `freeRev` is Go's `free` slice reversed, so Go's last element is the head.
  `take` pops the head (Go pops the last element) and `drop` conses onto the
  head (Go appends to the end).
* `holders` is a function; Go's `holders[b]` for `b < total`. It is an `Int`
  because Go's `drop` can drive it below zero.
* `seqs` holds Go's `tables` and `lens` maps as one association list.
* `retained` is Go's `retained[b]`: the holders of `b` that are Retains.
  Release may give back only those. It is a `Nat`: Release decrements it only
  after checking that it covers every occurrence, so Go's value is never
  negative either.

`ServeCert.KvOld` is the model before `retained` existed.

An operation returns `(ok, state)`; `ok = false` is Go's non-nil error.
-/

namespace ServeCert.Kv

/-- `upd f k v` is `f` with `k` mapped to `v`. -/
def upd {κ α : Type} [DecidableEq κ] (f : κ → α) (k : κ) (v : α) : κ → α :=
  fun x => if x = k then v else f x

/-- One sequence: Go's `tables[id]` and `lens[id]`. -/
structure Seq where
  id : Int
  table : List Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

structure St where
  bs : Nat
  total : Nat
  freeRev : List Nat
  holders : Nat → Int
  seqs : List Seq
  retained : Nat → Nat

/-- `NewBlockAllocator(bs, total)`: Go's free list is `[0, 1, ..., total-1]`. -/
def init (bs total : Nat) : St :=
  { bs, total, freeRev := (List.range total).reverse, holders := fun _ => 0,
    seqs := [], retained := fun _ => 0 }

/-- Go's `take`: pop the last free block and give it one holder. -/
def take (s : St) : Option (Nat × St) :=
  match s.freeRev with
  | [] => none
  | b :: rest => some (b, { s with freeRev := rest, holders := upd s.holders b 1 })

/-- Go's `drop`: remove one holder; at zero append the block to the free list. -/
def drop (s : St) (b : Nat) : St :=
  { s with holders := upd s.holders b (s.holders b - 1),
           freeRev := if s.holders b - 1 = 0 then b :: s.freeRev else s.freeRev }

/-- Go's `held(b) == nil`. -/
def held (s : St) (b : Int) : Bool :=
  decide (0 ≤ b) && decide (b < s.total) && decide (0 < s.holders b.toNat)

def lookup (s : St) (id : Int) : Option Seq :=
  s.seqs.find? (·.id == id)

def ceilDiv (t bs : Nat) : Nat :=
  t / bs + (if t % bs ≠ 0 then 1 else 0)

/-- AllocSequence's loop over `shared`: held, then not seen before. -/
def sharedOk (s : St) : List Int → List Int → Bool
  | [], _ => true
  | b :: bs, seen => held s b && !seen.contains b && sharedOk s bs (b :: seen)

/-- `holders[b]++`, as AllocSequence does for each shared block. -/
def incr (s : St) (b : Nat) : St :=
  { s with holders := upd s.holders b (s.holders b + 1) }

/-- `n` calls of `take`, in order. -/
def takeN : Nat → St → St × List Nat
  | 0, s => (s, [])
  | n + 1, s =>
    match take s with
    | none => (s, [])
    | some (b, s') => let r := takeN n s'; (r.1, b :: r.2)

def alloc (s : St) (id : Int) (shared : List Int) (tokens : Int) : Bool × St :=
  if (lookup s id).isSome then (false, s)
  else if tokens < 0 then (false, s)
  else if shared.length > tokens.toNat / s.bs then (false, s)
  else if !sharedOk s shared [] then (false, s)
  else if s.freeRev.length < ceilDiv tokens.toNat s.bs - shared.length then (false, s)
  else
    let sh := shared.map Int.toNat
    let s1 := sh.foldl incr s
    let r := takeN (ceilDiv tokens.toNat s.bs - shared.length) s1
    (true, { r.1 with seqs := r.1.seqs ++ [⟨id, sh ++ r.2, tokens.toNat⟩] })

/-- ValidateSequence's per-block loop: in range, held (> 0), not seen. -/
def tableOk (s : St) : List Nat → List Nat → Bool
  | [], _ => true
  | b :: bs, seen =>
    decide (b < s.total) && decide (0 < s.holders b) && !seen.contains b &&
      tableOk s bs (b :: seen)

/-- The checks of AppendToken that remain with no suspension and a live
allocation generation: ValidateSequence when `len > 0`, else an empty table. -/
def validate (s : St) (q : Seq) : Bool :=
  if 0 < q.len then q.table.length == ceilDiv q.len s.bs && tableOk s q.table []
  else q.table.isEmpty

def setSeq (id : Int) (f : Seq → Seq) (l : List Seq) : List Seq :=
  l.map fun r => if r.id = id then f r else r

def append (s : St) (id : Int) : Bool × St :=
  match lookup s id with
  | none => (false, s)
  | some q =>
    if !validate s q then (false, s)
    else if q.len % s.bs = 0 then
      match take s with
      | none => (false, s)
      | some (b, s1) =>
        (true, { s1 with seqs := setSeq id (fun r => { r with table := r.table ++ [b], len := r.len + 1 }) s1.seqs })
    else (true, { s with seqs := setSeq id (fun r => { r with len := r.len + 1 }) s.seqs })

/-- FreeSequence. It has no error result. -/
def free (s : St) (id : Int) : St :=
  match lookup s id with
  | none => s
  | some q =>
    let s1 := q.table.foldl drop s
    { s1 with seqs := s1.seqs.filter (·.id != id) }

def incrR (s : St) (b : Nat) : St :=
  { incr s b with retained := upd s.retained b (s.retained b + 1) }

def retain (s : St) (bs : List Int) : Bool × St :=
  if bs.all (held s) then (true, (bs.map Int.toNat).foldl incrR s) else (false, s)

/-- Release's check loop: held, then the running count of `b` is at most
`retained[b]`. -/
def relCheck (s : St) : List Int → (Int → Nat) → Bool
  | [], _ => true
  | b :: bs, cnt =>
    held s b && decide (cnt b + 1 ≤ s.retained b.toNat) &&
      relCheck s bs (upd cnt b (cnt b + 1))

/-- One Release occurrence: `retained[b]--`, then `drop(b)`. -/
def dropR (s : St) (b : Nat) : St :=
  { drop s b with retained := upd s.retained b (s.retained b - 1) }

def release (s : St) (bs : List Int) : Bool × St :=
  if relCheck s bs (fun _ => 0) then (true, (bs.map Int.toNat).foldl dropR s) else (false, s)

/-- One trace operation. -/
inductive Op where
  | alloc (id : Int) (tokens : Int) (shared : List Int)
  | append (id : Int)
  | free (id : Int)
  | retain (bs : List Int)
  | release (bs : List Int)
  deriving Repr

def step (s : St) : Op → Bool × St
  | .alloc id t sh => alloc s id sh t
  | .append id => append s id
  | .free id => (true, free s id)
  | .retain bs => retain s bs
  | .release bs => release s bs

/-- Run a list of operations, keeping the final state. -/
def run (s : St) (ops : List Op) : St :=
  ops.foldl (fun s o => (step s o).2) s

end ServeCert.Kv
