/-!
# Model

A model of llama-infer's serving prefix reuse: the in-place slot ledger
(`serve_slot_kv.go`), the content-addressed block pool
(`nvidia/x/nn/kv/prefix_hash.go`, `serve_prefix_cache.go`) and one serve
step as `serve_loop.go` and `serve_prefix_cache_cuda.go` drive them.

The host part (`Host`, `Host.step`) mirrors the Go code's decisions and is
what `prefixtrace` runs. The device part (`Dev`) is ghost state: for every
KV row of every sequence slot and every pool block it records the token
sequence the row was computed from, or `none` for a row computed from rows
that were not its own.
-/

namespace PrefixIsolation

abbrev Tok := Int

/-! ## Slot ledger: serveSlotKV -/

structure SlotEntry where
  tokens : List Tok := []
  validLen : Nat := 0
  lastUsed : Nat := 0
deriving Repr, DecidableEq, Inhabited

structure Slots where
  clock : Nat := 0
  slots : List SlotEntry := []
deriving Repr, Inhabited

def Slots.entry (s : Slots) (i : Nat) : SlotEntry := s.slots.getD i {}

/-- `lcp n a b` is the length of the common prefix of `a` and `b`, at most `n`. -/
def lcp : Nat → List Tok → List Tok → Nat
  | n + 1, x :: xs, y :: ys => if x = y then lcp n xs ys + 1 else 0
  | _, _, _ => 0

/-- `prefixLen` is `serveSlotKV.prefix`; `trust` is the planted reuse mutant. -/
def prefixLen (B : Nat) (e : SlotEntry) (prompt : List Tok) (trust : Bool) : Nat :=
  if prompt.length ≤ B then 0 else
  let limit := min e.validLen e.tokens.length
  if limit = 0 then 0 else
  let maxCmp := min limit prompt.length
  let l := if trust then maxCmp else lcp maxCmp e.tokens prompt
  let l := if prompt.length ≤ l then prompt.length - 1 else l
  l / B * B

/-- `selectFree` is `serveSlotKV.selectFreeSlot`: the index into `free` and
the matched prefix. -/
def selectFree (B : Nat) (trust : Bool) (s : Slots) (free : List Nat) (prompt : List Tok)
    (enabled : Bool) : Option (Nat × Nat) :=
  if free.isEmpty then none else
  let last := free.length - 1
  if !enabled then some (last, 0) else
  let slot0 := free.getD last 0
  let best := (List.range last).reverse.foldl
    (fun (acc : Nat × Nat × Nat) i =>
      let slot := free.getD i 0
      let m := prefixLen B (s.entry slot) prompt false
      let lu := (s.entry slot).lastUsed
      if acc.2.1 < m ∨ (m = acc.2.1 ∧ lu < acc.2.2) then (i, m, lu) else acc)
    (last, prefixLen B (s.entry slot0) prompt false, (s.entry slot0).lastUsed)
  some (best.1, prefixLen B (s.entry (free.getD best.1 0)) prompt trust)

def Slots.onAcquire (s : Slots) (slot matched : Nat) : Slots :=
  if slot < s.slots.length then
    let c := s.clock + 1
    let e := s.entry slot
    let e := if matched = 0 then { e with validLen := 0, tokens := [] }
      else if matched < e.validLen then { e with validLen := matched, tokens := e.tokens.take matched }
      else e
    { clock := c, slots := s.slots.set slot { e with lastUsed := c } }
  else s

def Slots.commit (s : Slots) (slot : Nat) (prompt : List Tok) : Slots :=
  if slot < s.slots.length then
    let c := s.clock + 1
    { clock := c, slots := s.slots.set slot { tokens := prompt, validLen := prompt.length, lastUsed := c } }
  else s

def Slots.invalidate (s : Slots) (slot : Nat) : Slots :=
  { s with slots := s.slots.set slot { s.entry slot with validLen := 0, tokens := [] } }

def Slots.reset (s : Slots) : Slots :=
  { clock := 0, slots := s.slots.map fun _ => {} }

/-! ## Block pool: kv.PrefixBlockCache -/

structure Entry where
  valid : Bool := false
  hash : Nat := 0
  parentHash : Nat := 0
  parentSlot : Option Nat := none
  parentGen : Nat := 0
  gen : Nat := 0
  tokens : List Tok := []
  lastUsed : Nat := 0
deriving Repr, DecidableEq, Inhabited

structure Pool where
  clock : Nat := 0
  nextGen : Nat := 0
  slots : List Entry := []
  byHash : List (Nat × Nat) := []
deriving Repr, Inhabited

/-- `blk B toks b` is block `b` of `toks`. -/
def blk (B : Nat) (toks : List Tok) (b : Nat) : List Tok := (toks.drop (b * B)).take B

def find (h : Nat) : List (Nat × Nat) → Option Nat
  | [] => none
  | (k, v) :: rest => if k = h then some v else find h rest

def erase (h : Nat) (m : List (Nat × Nat)) : List (Nat × Nat) := m.filter fun p => p.1 ≠ h

def Pool.touch (p : Pool) (i : Nat) : Pool :=
  let c := p.clock + 1
  { p with clock := c, slots := p.slots.set i { p.slots.getD i {} with lastUsed := c } }

/-- `lineage` is `validParentLineage`. -/
def lineage (p : Pool) (e : Entry) : Option Nat → Bool
  | none => e.parentSlot = none ∧ e.parentGen = 0
  | some q => match p.slots[q]? with
    | some f => f.valid ∧ e.parentSlot = some q ∧ e.parentGen = f.gen
    | none => false

/-- `hit p h parent prev bt` is the slot that matches block tokens `bt` with
hash `h`, or none, as MatchPrompt and StoreBlocks test it. -/
def hit (p : Pool) (h parent : Nat) (prev : Option Nat) (bt : List Tok) : Option Nat :=
  match find h p.byHash with
  | none => none
  | some i => match p.slots[i]? with
    | none => none
    | some e => if e.valid ∧ e.hash = h ∧ e.parentHash = parent ∧ e.tokens = bt ∧ lineage p e prev = true
      then some i else none

/-- `matchLoop` is MatchPrompt's loop over blocks `b, b+1, …` with hashes `hs`. -/
def matchLoop (B : Nat) (toks : List Tok) : Pool → List Nat → Nat → Nat → Option Nat → Pool × List Nat
  | p, [], _, _, _ => (p, [])
  | p, h :: hs, b, parent, prev =>
    match hit p h parent prev (blk B toks b) with
    | none => (p, [])
    | some i =>
      let r := matchLoop B toks (p.touch i) hs (b + 1) h (some i)
      (r.1, i :: r.2)

def maxPrefixBlocks (B n : Nat) : Nat := if n ≤ B then 0 else (n - 1) / B

/-- `matchPrompt` is MatchPrompt: the pool slots of the matched blocks. -/
def matchPrompt (B : Nat) (p : Pool) (toks : List Tok) (hashes : List Nat) : Pool × List Nat :=
  if toks.isEmpty then (p, []) else
  matchLoop B toks p (hashes.take (maxPrefixBlocks B toks.length)) 0 0 none

/-- `oldest p pinned acc is` is the unpinned slot in `is` (or `acc`) used
least recently, the first on ties. -/
def oldest (p : Pool) (pinned : List Nat) : Option Nat → List Nat → Option Nat
  | acc, [] => acc
  | acc, i :: is =>
    if i ∈ pinned then oldest p pinned acc is else
    match acc with
    | none => oldest p pinned (some i) is
    | some v => oldest p pinned (if (p.slots.getD i {}).lastUsed < (p.slots.getD v {}).lastUsed then some i else some v) is

/-- `lru` is allocSlotLocked with the default (nil) eviction order. -/
def lru (p : Pool) (pinned : List Nat) : Option Nat :=
  match (List.range p.slots.length).find? (fun i => !(p.slots.getD i {}).valid ∧ i ∉ pinned) with
  | some i => some i
  | none => oldest p pinned none (List.range p.slots.length)

/-- `Pick` chooses the slot a new block evicts. Go's allocSlotLocked never
returns a pinned slot, whatever its eviction order. -/
structure Pick where
  pick : Pool → List Nat → Option Nat
  unpinned : ∀ p pinned i, pick p pinned = some i → i ∉ pinned

theorem oldest_unpinned (p : Pool) (pinned : List Nat) :
    ∀ (is : List Nat) (acc : Option Nat) (i : Nat), (∀ v, acc = some v → v ∉ pinned) →
      oldest p pinned acc is = some i → i ∉ pinned := by
  intro is
  induction is with
  | nil => intro acc i hacc h; exact hacc i h
  | cons x xs ih =>
    intro acc i hacc h
    unfold oldest at h
    by_cases hx : x ∈ pinned
    · simp only [hx, ite_true] at h; exact ih acc i hacc h
    · simp only [hx, ite_false] at h
      cases acc with
      | none => exact ih _ i (by intro v hv; cases hv; exact hx) h
      | some w =>
        refine ih _ i ?_ h
        intro v hv
        split at hv
        · cases hv; exact hx
        · cases hv; exact hacc w rfl

theorem lru_unpinned (p : Pool) (pinned : List Nat) (i : Nat) (h : lru p pinned = some i) :
    i ∉ pinned := by
  unfold lru at h
  split at h
  · rename_i j hj
    cases h
    have := List.find?_some hj
    simp_all
  · exact oldest_unpinned p pinned _ none i (by intro v hv; cases hv) h

def lruPick : Pick := ⟨lru, lru_unpinned⟩

/-- `drop p h` drops the entry resident under `h`, which failed a check. -/
def Pool.drop (p : Pool) (h : Nat) : Pool :=
  match find h p.byHash with
  | none => p
  | some i => match p.slots[i]? with
    | none => p
    | some e => { p with byHash := erase h p.byHash, slots := p.slots.set i { e with valid := false } }

/-- `genOf p prev` is the generation of block `prev`, 0 for none. -/
def Pool.genOf (p : Pool) : Option Nat → Nat
  | none => 0
  | some q => (p.slots.getD q {}).gen

/-- `put p j h parent prev bt` stores block tokens `bt`, hash `h`, in slot
`j`, after block `prev` of the chain. -/
def Pool.put (p : Pool) (j h parent : Nat) (prev : Option Nat) (bt : List Tok) : Pool :=
  let pg := p.genOf prev
  let old := p.slots.getD j {}
  let bh := if old.valid then erase old.hash p.byHash else p.byHash
  let g := p.nextGen + 1
  let c := p.clock + 1
  { clock := c, nextGen := g, byHash := (h, j) :: erase h bh,
    slots := p.slots.set j { valid := true, hash := h, parentHash := parent, parentSlot := prev,
                             parentGen := pg, gen := g, tokens := bt, lastUsed := c } }

/-- `storeLoop` is StoreBlocks' loop over blocks `b, b+1, …` with hashes
`hs`: it returns the pool and the writes (block, pool slot). -/
def storeLoop (B : Nat) (pk : Pick) (toks : List Tok) :
    Pool → List Nat → Nat → Nat → Option Nat → List Nat → Pool × List (Nat × Nat)
  | p, [], _, _, _, _ => (p, [])
  | p, h :: hs, b, parent, prev, pinned =>
    match hit p h parent prev (blk B toks b) with
    | some i => storeLoop B pk toks (p.touch i) hs (b + 1) h (some i) (i :: pinned)
    | none =>
      let p := p.drop h
      match pk.pick p pinned with
      | none => (p, [])
      | some j =>
        let r := storeLoop B pk toks (p.put j h parent prev (blk B toks b)) hs (b + 1) h (some j) (j :: pinned)
        (r.1, (b, j) :: r.2)

/-- `storeBlocks` is StoreBlocks(toks, upTo). -/
def storeBlocks (B : Nat) (pk : Pick) (p : Pool) (toks : List Tok) (hashes : List Nat)
    (upTo : Nat) : Pool × List (Nat × Nat) :=
  if toks.length < B then (p, []) else
  let upTo := if upTo = 0 ∨ toks.length < upTo then toks.length else upTo
  storeLoop B pk toks p (hashes.take (upTo / B)) 0 0 none []

def Pool.reset (p : Pool) : Pool := { slots := p.slots.map fun _ => {} }

/-! ## Serving: serveLoop and serveBackend -/

/-- `Config` fixes the block size, the eviction choice and the variants. -/
structure Config where
  B : Nat := 16
  pick : Pick := lruPick
  /-- trust is the planted reuse mutant (prefixmutant_reuse). -/
  trust : Bool := false
  /-- inflate is the planted counter mutant (prefixmutant_counter). -/
  inflate : Bool := false
  /-- flushReset makes a failed store flush reset the pool, as abortPrefixStep
  does for every other failure. -/
  flushReset : Bool := true

structure Counters where
  hits : Nat := 0
  total : Nat := 0
  hitPrompts : Nat := 0
  missPrompts : Nat := 0
deriving Repr, DecidableEq, Inhabited

/-- A request holding a slot: `servePrompt` and its sequence. -/
structure Req where
  id : Nat
  slot : Nat
  prompt : List Tok
  hashes : List Nat
  gen : List Tok := []
  next : Nat := 0
  slotMatched : Nat := 0
  checked : Bool := false
  failed : Bool := false
deriving Repr, Inhabited

def Req.seq (r : Req) : List Tok := r.prompt ++ r.gen

structure Host where
  slots : Slots
  pool : Pool
  free : List Nat
  reqs : List Req := []
  ctr : Counters := {}
deriving Repr, Inhabited

def Host.init (nslots capacity : Nat) : Host :=
  { slots := { slots := List.replicate nslots {} },
    pool := { slots := List.replicate capacity {} },
    free := (List.range nslots).reverse }

def Host.req? (h : Host) (id : Nat) : Option Req := h.reqs.find? (·.id = id)

def Host.setReq (h : Host) (r : Req) : Host :=
  { h with reqs := h.reqs.map fun q => if q.id = r.id then r else q }

/-- `admit` is acquireForPrompt: the slot and its matched prefix. -/
def Host.admit (cfg : Config) (h : Host) (id : Nat) (prompt : List Tok) (hashes : List Nat)
    (enabled : Bool) : Host × Option (Nat × Nat) :=
  if (h.req? id).isSome then (h, none) else
  match selectFree cfg.B cfg.trust h.slots h.free prompt enabled with
  | none => (h, none)
  | some (idx, m) =>
    let slot := h.free.getD idx 0
    ({ h with free := h.free.eraseIdx idx, slots := h.slots.onAcquire slot m,
              reqs := h.reqs ++ [{ id, slot, prompt, hashes, slotMatched := m }] },
     some (slot, m))

/-- `release` is serveLoop.release, when a request ends. -/
def Host.release (h : Host) (id : Nat) : Host :=
  match h.req? id with
  | none => h
  | some r => { h with reqs := h.reqs.filter (·.id ≠ id), free := h.free ++ [r.slot] }

/-- `cancel` is finishPrompt with an error: invalidate, then release. -/
def Host.cancel (h : Host) (id : Nat) : Host :=
  match h.req? id with
  | none => h
  | some r => { h with slots := h.slots.invalidate r.slot }.release id

/-- What preparePromptPrefixLocked decided for a prompt. -/
structure Prep where
  cached : Nat
  usePool : Bool
  blocks : List Nat
  hits : Nat
deriving Repr, DecidableEq, Inhabited

/-- `observe` is observePromptWithSlot. -/
def observe (cfg : Config) (p : Pool) (c : Counters) (toks : List Tok) (hashes : List Nat)
    (slotCached : Nat) : Pool × Counters × Prep :=
  if toks.isEmpty then (p, c, ⟨0, false, [], 0⟩) else
  let (p, blocks) := matchPrompt cfg.B p toks hashes
  let l2 := blocks.length * cfg.B
  let (cached, usePool) := if slotCached < l2 ∧ !blocks.isEmpty then (l2, true) else (slotCached, false)
  let hits := if cfg.inflate then toks.length - 1 else cached
  let c := { c with total := c.total + toks.length }
  let c := if 0 < hits then { c with hits := c.hits + hits, hitPrompts := c.hitPrompts + 1 }
    else { c with missPrompts := c.missPrompts + 1 }
  (p, c, ⟨cached, usePool, blocks, hits⟩)

/-- `pairs b ps` numbers the pool slots `ps` as sequence blocks `b, b+1, …`. -/
def pairs : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | b, p :: ps => (b, p) :: pairs (b + 1) ps

/-- `prepare` is preparePromptPrefixLocked for request `r`. It returns the
request with its new start (`next`) and the pool-to-slot restores
(sequence block, pool slot). -/
def Host.prepare (cfg : Config) (h : Host) (r : Req) (enabled : Bool) :
    Host × Req × Prep × List (Nat × Nat) :=
  let r := { r with checked := true }
  if !enabled then
    ({ h with slots := h.slots.invalidate r.slot }, { r with slotMatched := 0 }, ⟨0, false, [], 0⟩, [])
  else
  let slotCached := min r.slotMatched (prefixLen cfg.B (h.slots.entry r.slot) r.prompt cfg.trust)
  let (pool, ctr, pr) := observe cfg h.pool h.ctr r.prompt r.hashes slotCached
  let h := { h with pool, ctr }
  if pr.cached = 0 then
    ({ h with slots := h.slots.invalidate r.slot }, { r with slotMatched := 0 }, pr, [])
  else if !pr.usePool then
    (h, { r with slotMatched := pr.cached, next := pr.cached }, pr, [])
  else
    ({ h with slots := h.slots.invalidate r.slot }, { r with slotMatched := 0, next := pr.cached }, pr,
     pairs 0 pr.blocks)

inductive Part where
  /-- A prefill chunk of at most `k` rows; `enabled` is the step's prefix
  cache setting and `commit` whether the settings generation is unchanged
  when the chunk ends the prompt. -/
  | prompt (id k : Nat) (enabled commit : Bool)
  /-- A decode row for `tok`, the request's latest sampled token. -/
  | decode (id : Nat) (tok : Tok)
deriving Repr, Inhabited

/-- How a step ends; see serveStep.run, abortPrefixStep and the flushes. -/
inductive Outcome where
  | ok
  /-- failRestore: before or during the pool-to-slot restores. -/
  | failRestore
  /-- failCompute: during the layer kernels. -/
  | failCompute
  /-- failStore: during flushPrefixStoresAsync. -/
  | failStore
  /-- failAfter: after the stores were launched. -/
  | failAfter
deriving Repr, DecidableEq, Inhabited

/-- A `Plan` is one row range of a step: the request's slot and sequence,
the rows `[start, start + k)` it computes, and what the host decided. -/
structure Plan where
  id : Nat
  slot : Nat
  seq : List Tok
  start : Nat
  k : Nat
  isFirst : Bool := false
  restores : List (Nat × Nat) := []
  last : Bool := false
  commit : Bool := false
  prompt : Bool := true
  enabled : Bool := false
  prep : Option Prep := none
deriving Repr, Inhabited

/-- `plan1` takes one part through the host loop of serveLoop.step: the
first chunk prepares, then the request advances by up to `k` rows. -/
def Host.plan1 (cfg : Config) (h : Host) : Part → Host × Option Plan
  | .prompt id k enabled commit =>
    match h.req? id with
    | none => (h, none)
    | some r =>
      if r.failed ∨ r.prompt.length ≤ r.next ∨ k = 0 then (h, none) else
      let first := !r.checked
      let (h, r, prep, rs) := if first then
          let (h, r, pr, rs) := h.prepare cfg r enabled
          (h, r, some pr, rs)
        else (h, r, none, [])
      let k := min k (r.prompt.length - r.next)
      let r' := { r with next := r.next + k }
      let pl : Plan :=
        { id := id, slot := r.slot, seq := r.prompt, start := r.next, k := k,
          isFirst := first, restores := rs, last := r'.next = r.prompt.length, commit := commit,
          enabled := enabled, prep := prep }
      (h.setReq r', some pl)
  | .decode id tok =>
    match h.req? id with
    | none => (h, none)
    | some r =>
      if r.failed ∨ !r.checked ∨ r.next < r.prompt.length ∨ r.next ≠ r.seq.length then (h, none) else
      let r' := { r with gen := r.gen ++ [tok], next := r.next + 1 }
      (h.setReq r', some { id := id, slot := r.slot, seq := r'.seq, start := r.next, k := 1, prompt := false })

def Part.id : Part → Nat
  | .prompt id .. => id
  | .decode id _ => id

/-- `planFrom` takes the parts through the host loop. A step holds at most
one part per request, as serveLoop's pending prompts and decode rows do;
`seen` holds the requests already given one. -/
def Host.planFrom (cfg : Config) (seen : List Nat) (h : Host) : List Part → Host × List Plan
  | [] => (h, [])
  | p :: ps =>
    if p.id ∈ seen then h.planFrom cfg seen ps else
    let (h, o) := h.plan1 cfg p
    let (h, pls) := h.planFrom cfg (p.id :: seen) ps
    (h, o.toList ++ pls)

def Host.plan (cfg : Config) (h : Host) (parts : List Part) : Host × List Plan := h.planFrom cfg [] parts

/-- A store transfer: the slot and sequence it copies from, and its writes. -/
structure Store where
  slot : Nat
  seq : List Tok
  writes : List (Nat × Nat)
deriving Repr, Inhabited

/-- `stores` is queuePromptPrefixStores for every prompt chunk in the step. -/
def Host.stores (cfg : Config) (h : Host) : List Plan → Host × List Store
  | [] => (h, [])
  | pl :: pls =>
    if !pl.prompt ∨ !pl.enabled then h.stores cfg pls else
    let hashes := ((h.req? pl.id).map (·.hashes)).getD []
    let (pool, ws) := storeBlocks cfg.B cfg.pick h.pool pl.seq hashes (pl.start + pl.k)
    let (h', sts) := { h with pool }.stores cfg pls
    (h', if ws.isEmpty then sts else ⟨pl.slot, pl.seq, ws⟩ :: sts)

/-- `finish` is the host side after the device: commit or invalidate each
finished prompt on success; on failure, invalidate every slot in the step,
reset the pool when abortPrefixStep finds stores pending, and fail the
requests. -/
def Host.finish (cfg : Config) (h : Host) (pls : List Plan) (sts : List Store) (out : Outcome) : Host :=
  match out with
  | .ok => pls.foldl (fun h pl =>
      if pl.prompt ∧ pl.last then
        { h with slots := if pl.enabled ∧ pl.commit then h.slots.commit pl.slot pl.seq else h.slots.invalidate pl.slot }
      else h) h
  | _ =>
    let pending := match out with
      | .failRestore | .failCompute => true
      | .failStore => cfg.flushReset
      | _ => false
    let h := if pending && !sts.isEmpty then { h with pool := h.pool.reset, ctr := {} } else h
    pls.foldl (fun h pl =>
      let h := { h with slots := h.slots.invalidate pl.slot }
      match h.req? pl.id with
      | some r => h.setReq { r with failed := true }
      | none => h) h

/-- The host step and what it decided. -/
def Host.stepParts (cfg : Config) (h : Host) (parts : List Part) (out : Outcome) :
    Host × List Plan × List Store :=
  let (h1, pls) := h.plan cfg parts
  let (h2, sts) := h1.stores cfg pls
  (h2.finish cfg pls sts out, pls, sts)

/-! ## Device: ghost KV provenance -/

/-- `Cell` is the ghost value of one KV row: never written (`none`),
computed from a token sequence (`row`), or written by failed work or by
attention over rows that were not its own (`junk`). -/
inductive Cell where
  | none
  | row (toks : List Tok)
  | junk
deriving Repr, DecidableEq, Inhabited

/-- `Rows` gives each row of each slot (or pool block) its `Cell`. -/
abbrev Rows := Nat → Nat → Cell

structure Dev where
  kv : Rows := fun _ _ => .none
  pkv : Rows := fun _ _ => .none
  /-- pctx is the sequence a pool block's last row was computed from. -/
  pctx : Nat → List Tok := fun _ => []

/-- `own kv s seq n`: rows `[0, n)` of slot `s` were computed from `seq`. -/
def own (kv : Rows) (s : Nat) (seq : List Tok) (n : Nat) : Prop :=
  ∀ j, j < n → kv s j = .row (seq.take (j + 1))

instance (kv : Rows) (s : Nat) (seq : List Tok) (n : Nat) : Decidable (own kv s seq n) := by
  unfold own; infer_instance

/-- `restore1` copies pool block `p` into block `b` of slot `s`. -/
def restore1 (B : Nat) (d : Dev) (s b p : Nat) : Dev :=
  { d with kv := fun s' j => if s' = s ∧ b * B ≤ j ∧ j < b * B + B then d.pkv p (j - b * B) else d.kv s' j }

def restores (B : Nat) (d : Dev) (pls : List Plan) : Dev :=
  pls.foldl (fun d pl => pl.restores.foldl (fun d bp => restore1 B d pl.slot bp.1 bp.2) d) d

/-- `compute1` computes rows `[start, start + k)` of a plan's slot: each is
the plan's own row if every row before `start` is, and none otherwise. -/
def compute1 (d : Dev) (pl : Plan) : Dev :=
  let ok := decide (own d.kv pl.slot pl.seq pl.start)
  { d with kv := fun s j =>
      if s = pl.slot ∧ pl.start ≤ j ∧ j < pl.start + pl.k then
        (if ok then .row (pl.seq.take (j + 1)) else .junk)
      else d.kv s j }

def compute (d : Dev) (pls : List Plan) : Dev := pls.foldl compute1 d

/-- `copy1` copies block `b` of slot `s`, computed from `seq`, into pool block `p`. -/
def copy1 (B : Nat) (s : Nat) (seq : List Tok) (d : Dev) (bp : Nat × Nat) : Dev :=
  { d with pkv := fun p o => if p = bp.2 ∧ o < B then d.kv s (bp.1 * B + o) else d.pkv p o,
           pctx := fun p => if p = bp.2 then seq.take ((bp.1 + 1) * B) else d.pctx p }

def copies (B : Nat) (d : Dev) (sts : List Store) : Dev :=
  sts.foldl (fun d st => st.writes.foldl (copy1 B st.slot st.seq) d) d

/-- `junkSlots` overwrites the rows of every slot in the step with `junk`. -/
def junkSlots (d : Dev) (pls : List Plan) (junk : Rows) : Dev :=
  { d with kv := fun s j => if pls.any (·.slot = s) then junk s j else d.kv s j }

/-- `junkPool` overwrites the pool blocks the step stores to with `junk`. -/
def junkPool (d : Dev) (sts : List Store) (junk : Rows) : Dev :=
  { d with pkv := fun p o => if sts.any (fun st => st.writes.any (·.2 = p)) then junk p o else d.pkv p o }

/-- The device side of a step, in stream order: restores, the layer
kernels, the stores. A failure leaves junk where the failed work wrote. -/
def devStep (B : Nat) (d : Dev) (pls : List Plan) (sts : List Store) (out : Outcome) (junk : Rows) : Dev :=
  match out with
  | .ok | .failAfter => copies B (compute (restores B d pls) pls) sts
  | .failRestore | .failCompute => junkSlots d pls junk
  | .failStore => junkPool (compute (restores B d pls) pls) sts junk

/-- `attends d pls`: computing the plans in order on `d`, each finds rows
`[0, start)` of its slot computed from its own sequence. -/
def attends : Dev → List Plan → Prop
  | _, [] => True
  | d, pl :: pls => own d.kv pl.slot pl.seq pl.start ∧ attends (compute1 d pl) pls

/-! ## The system -/

inductive Event where
  | admit (id : Nat) (prompt : List Tok) (hashes : List Nat) (enabled : Bool)
  | step (parts : List Part) (out : Outcome) (junk : Rows := fun _ _ => .junk)
  | release (id : Nat)
  | cancel (id : Nat)
  /-- resetSlots is serveBackend.resetSlotKV, on a settings change. -/
  | resetSlots

structure State where
  host : Host
  dev : Dev := {}

def State.init (nslots capacity : Nat) : State := { host := Host.init nslots capacity }

def State.step (cfg : Config) (σ : State) : Event → State
  | .admit id prompt hashes enabled => { σ with host := (σ.host.admit cfg id prompt hashes enabled).1 }
  | .step parts out junk =>
    let (h, pls, sts) := σ.host.stepParts cfg parts out
    { host := h, dev := devStep cfg.B σ.dev pls sts out junk }
  | .release id => { σ with host := σ.host.release id }
  | .cancel id => { σ with host := σ.host.cancel id }
  | .resetSlots => { σ with host := { σ.host with slots := σ.host.slots.reset } }

def run (cfg : Config) (σ : State) (evs : List Event) : State := evs.foldl (State.step cfg) σ

/-- `restored cfg σ parts` is the device after the step's restores, with the
plans: what each prefill chunk and decode row attends to. -/
def restored (cfg : Config) (σ : State) (parts : List Part) : Dev × List Plan :=
  let pls := (σ.host.plan cfg parts).2
  (restores cfg.B σ.dev pls, pls)

end PrefixIsolation
