import WavePP.Reconcile

/-!
# WavePP Multi-Stage Admission Model

Executable Lean 4 model of `examples/internal/wavepp`:
- one shared prefix index (abstracted to logical block IDs and per-stage cache residency),
- `P` independent per-stage KV pools (`StageState`),
- per-stage lease, capacity escrow, 2-phase victim substitution (acquire `v'` before
  releasing `v`), monotone reconciliation (`reconcile`), materialization, cancellation,
  finish, and local/tree eviction.
-/

namespace WavePP

structure EscrowEntry where
  reqId     : Nat
  freeCount : Nat
  victims   : List Nat
  deriving Repr, DecidableEq

structure LeaseEntry where
  reqId  : Nat
  blocks : List Nat
  deriving Repr, DecidableEq

structure SeqEntry where
  reqId  : Nat
  suffix : Nat
  shared : List Nat
  deriving Repr, DecidableEq

structure StageState where
  totalBlocks : Nat
  freeBlocks  : Nat
  floor       : Nat
  cached      : List Nat
  leases      : List LeaseEntry
  escrows     : List EscrowEntry
  seqs        : List SeqEntry
  deriving Repr, DecidableEq

structure Req where
  id        : Nat
  numTokens : Nat
  endpoint  : Nat
  matStages : List Nat
  deriving Repr, DecidableEq

structure SystemState where
  blockSize : Nat
  stages    : List StageState
  reqs      : List Req
  deriving Repr, DecidableEq

/-! ### Accounting helpers (structurally recursive for clean inductions) -/

def sumFreeEscrow : List EscrowEntry → Nat
  | [] => 0
  | e :: rest => e.freeCount + sumFreeEscrow rest

def allVictims : List EscrowEntry → List Nat
  | [] => []
  | e :: rest => e.victims ++ allVictims rest

def sumEscrowTotal : List EscrowEntry → Nat
  | [] => 0
  | e :: rest => e.freeCount + e.victims.length + sumEscrowTotal rest

def allLeased : List LeaseEntry → List Nat
  | [] => []
  | l :: rest => l.blocks ++ allLeased rest

def allSeqShared : List SeqEntry → List Nat
  | [] => []
  | q :: rest => q.shared ++ allSeqShared rest

def sumAdmittedSuffix (B : Nat) (reqs : List Req) (s : Nat) : Nat :=
  match reqs with
  | [] => 0
  | r :: rest =>
    (if s ∈ r.matStages then 0 else suffixBlocks r.numTokens r.endpoint B) +
      sumAdmittedSuffix B rest s

def StageState.init (total floor : Nat) : StageState :=
  { totalBlocks := total
    freeBlocks := total
    floor := floor
    cached := []
    leases := []
    escrows := []
    seqs := [] }

def SystemState.init (blockSize : Nat) (stageCaps : List (Nat × Nat)) : SystemState :=
  { blockSize := blockSize
    stages := stageCaps.map fun (tot, fl) => StageState.init tot fl
    reqs := [] }

/-- Longest contiguous prefix of `lids` currently resident in `st.cached`. -/
def residentPrefix (st : StageState) : List Nat → Nat
  | [] => 0
  | lid :: rest => if lid ∈ st.cached then 1 + residentPrefix st rest else 0

/-! ### List update primitives for escrow entries -/

/-- Add 1 free-escrow unit to the entry for `ownerId`. -/
def addFreeEscrow (ownerId : Nat) : List EscrowEntry → List EscrowEntry
  | [] => []
  | e :: rest =>
    if e.reqId == ownerId then
      { e with freeCount := e.freeCount + 1 } :: rest
    else
      e :: addFreeEscrow ownerId rest

/-- Prepend replacement victim `v'` to the entry for `ownerId`. -/
def addVictimEscrow (ownerId v' : Nat) : List EscrowEntry → List EscrowEntry
  | [] => []
  | e :: rest =>
    if e.reqId == ownerId then
      { e with victims := v' :: e.victims } :: rest
    else
      e :: addVictimEscrow ownerId v' rest

/-- Remove victim `v` from the entry for `ownerId` (assuming `v` appears once). -/
def removeVictimEscrow (ownerId v : Nat) : List EscrowEntry → List EscrowEntry
  | [] => []
  | e :: rest =>
    if e.reqId == ownerId then
      { e with victims := e.victims.filter (· != v) } :: rest
    else
      e :: removeVictimEscrow ownerId v rest

/-- Convert victim `v` held by whoever owns it into `+1` free-escrow unit
(used when `evictTree` evicts an unpinned block that was escrowed as a victim). -/
def convertVictimToFree (v : Nat) : List EscrowEntry → List EscrowEntry
  | [] => []
  | e :: rest =>
    if v ∈ e.victims then
      { e with freeCount := e.freeCount + 1, victims := e.victims.filter (· != v) } :: rest
    else
      e :: convertVictimToFree v rest

/-! ### Victim substitution (2-phase: acquire `v'` before releasing `v`) -/

/-- Find the request ID that currently holds `victim` in its escrow on `st`. -/
def findVictimOwner (es : List EscrowEntry) (victim : Nat) : Option Nat :=
  match es.find? (fun e => decide (victim ∈ e.victims)) with
  | some e => some e.reqId
  | none => none

/-- Pick the first cached block on `st` eligible as an eviction victim and not in `exclude`. -/
def pickVictim (st : StageState) (exclude : List Nat) : Option Nat :=
  st.cached.find? fun b =>
    !decide (b ∈ exclude) &&
    !decide (b ∈ allVictims st.escrows) &&
    !decide (b ∈ allLeased st.leases) &&
    !decide (b ∈ allSeqShared st.seqs)

/-- Phase 1 of victim substitution: acquire a replacement (either 1 free block
above `st.floor`, or an eligible cached block `v' ∉ exclude`) for `ownerId`
BEFORE releasing the original victim `v`. -/
def substituteAcquire (st : StageState) (ownerId : Nat) (exclude : List Nat) : Option StageState :=
  if st.floor + sumFreeEscrow st.escrows < st.freeBlocks then
    some { st with escrows := addFreeEscrow ownerId st.escrows }
  else
    match pickVictim st exclude with
    | some v' => some { st with escrows := addVictimEscrow ownerId v' st.escrows }
    | none => none

/-- Phase 2 of victim substitution: release original victim `v` from `ownerId`
after Phase 1 succeeded and the capacity floor still holds. -/
def substituteRelease (st : StageState) (ownerId victim : Nat) : StageState :=
  { st with escrows := removeVictimEscrow ownerId victim st.escrows }

/-- Substitute one conflicted `victim` on `st` using acquire-before-release. -/
def substituteOne (st : StageState) (victim : Nat) (exclude : List Nat) : Option StageState :=
  match findVictimOwner st.escrows victim with
  | none => some st
  | some ownerId =>
    match substituteAcquire st ownerId (victim :: exclude) with
    | none => none
    | some st1 =>
      if st1.floor + sumFreeEscrow st1.escrows ≤ st1.freeBlocks then
        some (substituteRelease st1 ownerId victim)
      else
        none

/-- Substitute all blocks in `lids` that collide with existing victim escrows on `st`. -/
def substituteMany (st : StageState) (lids exclude : List Nat) : Option StageState :=
  match lids with
  | [] => some st
  | lid :: rest =>
    match substituteOne st lid exclude with
    | none => none
    | some st1 => substituteMany st1 rest exclude

/-! ### Per-stage capacity escrow -/

/-- Pick up to `k` distinct eligible victims from `st.cached`, excluding `exclude`. -/
def pickVictims (st : StageState) (k : Nat) (exclude : List Nat) : Option (List Nat) :=
  match k with
  | 0 => some []
  | k' + 1 =>
    match pickVictim st exclude with
    | none => none
    | some v =>
      match pickVictims st k' (v :: exclude) with
      | none => none
      | some rest => some (v :: rest)

/-- Reserve `need` suffix blocks and record `leased` on stage `st` for `reqId`. -/
def reserveEscrow (st : StageState) (reqId need : Nat) (leased : List Nat) : Option StageState :=
  if st.floor + sumFreeEscrow st.escrows > st.freeBlocks then
    none
  else
    let availFree := st.freeBlocks - (st.floor + sumFreeEscrow st.escrows)
    let takeFree := Nat.min need availFree
    let rem := need - takeFree
    match pickVictims st rem leased with
    | none => none
    | some picked =>
      some { st with
        leases := LeaseEntry.mk reqId leased :: st.leases
        escrows := EscrowEntry.mk reqId takeFree picked :: st.escrows }

/-- Stage-level admission: substitute conflicted victims for `leased`, then
reserve `need` suffix blocks and record the stage lease. -/
def admitStage (st : StageState) (reqId need : Nat) (leased : List Nat) : Option StageState :=
  if decide (∀ b ∈ leased, b ∈ st.cached) then
    match substituteMany st leased leased with
    | none => none
    | some st1 => reserveEscrow st1 reqId need leased
  else
    none

/-! ### System-level operations -/

structure AdmitOutcome where
  endpoint     : Nat
  suffixBlocks : Nat
  rounds       : Nat
  deriving Repr, DecidableEq

/-- `admit` runs monotone reconciliation across all stages (with optional
per-stage cap functions `caps`), then atomically substitutes victims and
reserves escrow on every stage. Any stage shortfall leaves `σ` unchanged. -/
def SystemState.admit (σ : SystemState) (reqId numTokens : Nat) (matchedLIDs : List Nat)
    (stageCaps : List (Nat → Nat) := []) : SystemState × Option AdmitOutcome :=
  if σ.blockSize == 0 || numTokens == 0 || decide (reqId ∈ σ.reqs.map (·.id)) then
    (σ, none)
  else
    let bMax := maxReuseBlocks numTokens σ.blockSize
    let e0 := Nat.min matchedLIDs.length bMax
    let reports : Nat → List Nat := fun e =>
      (List.range σ.stages.length).map fun i =>
        match σ.stages[i]? with
        | none => 0
        | some st =>
          let res := residentPrefix st (matchedLIDs.take e)
          match stageCaps[i]? with
          | none => Nat.min res e
          | some capFn => Nat.min (Nat.min res (capFn e)) e
    let (eStar, rounds) := reconcile bMax e0 reports
    let leased := matchedLIDs.take eStar
    let need := suffixBlocks numTokens eStar σ.blockSize
    match σ.stages.mapM (fun st => admitStage st reqId need leased) with
    | none => (σ, none)
    | some stages' =>
      let r : Req := { id := reqId, numTokens := numTokens, endpoint := eStar, matStages := [] }
      ({ σ with stages := stages', reqs := r :: σ.reqs },
       some { endpoint := eStar, suffixBlocks := need, rounds := rounds })

/-- Update the element at index `idx` of `xs` with `f`. -/
def updateAt {α : Type} (idx : Nat) (f : α → α) : List α → List α
  | [] => []
  | x :: xs => match idx with
    | 0 => f x :: xs
    | k + 1 => x :: updateAt k f xs

/-- `materializeStage` transitions `reqId` on `stageIdx` from lease + escrow to
sequence ownership: evicts `reqId`'s victims on `stageIdx`, allocates `need`
blocks from `freeBlocks`, releases ONLY `stageIdx`'s lease and escrow, and
records `stageIdx` as materialized. -/
def SystemState.materializeStage (σ : SystemState) (reqId stageIdx : Nat) : SystemState × Bool :=
  match σ.reqs.find? (·.id == reqId), σ.stages[stageIdx]? with
  | some r, some st =>
    if decide (stageIdx ∈ r.matStages) then
      (σ, false)
    else
      match st.escrows.find? (·.reqId == reqId) with
      | none => (σ, false)
      | some e =>
        let need := e.freeCount + e.victims.length
        if st.freeBlocks + e.victims.length < need then
          (σ, false)
        else
          let shared := match st.leases.find? (·.reqId == reqId) with
            | some l => l.blocks
            | none => []
          let st' : StageState := { st with
            freeBlocks := st.freeBlocks + e.victims.length - need
            cached := st.cached.filter (fun b => !decide (b ∈ e.victims))
            leases := st.leases.filter (·.reqId != reqId)
            escrows := st.escrows.filter (·.reqId != reqId)
            seqs := SeqEntry.mk reqId need shared :: st.seqs }
          let reqs' := σ.reqs.map fun q =>
            if q.id == reqId then { q with matStages := stageIdx :: q.matStages } else q
          ({ σ with stages := updateAt stageIdx (fun _ => st') σ.stages, reqs := reqs' }, true)
  | _, _ => (σ, false)

/-- `cancel` cancels `reqId` in any phase: on unmaterialized stages releases
escrow first then lease; on materialized stages frees the sequence. -/
def SystemState.cancel (σ : SystemState) (reqId : Nat) : SystemState × Bool :=
  match σ.reqs.find? (·.id == reqId) with
  | none => (σ, false)
  | some r =>
    let stages' := (List.range σ.stages.length).map fun i =>
      match σ.stages[i]? with
      | none => StageState.init 0 0
      | some st =>
        if decide (i ∈ r.matStages) then
          let freed := match st.seqs.find? (·.reqId == reqId) with
            | some q => q.suffix
            | none => 0
          { st with
            freeBlocks := st.freeBlocks + freed
            seqs := st.seqs.filter (·.reqId != reqId) }
        else
          -- Release escrow FIRST, then lease.
          let st1 := { st with escrows := st.escrows.filter (·.reqId != reqId) }
          { st1 with leases := st1.leases.filter (·.reqId != reqId) }
    ({ σ with stages := stages', reqs := σ.reqs.filter (·.id != reqId) }, true)

/-- `finish` completes a request materialized on all stages, caching up to
`q.suffix` new logical block IDs on each stage and freeing the remaining
sequence blocks. -/
def SystemState.finish (σ : SystemState) (reqId : Nat) (newLIDs : List Nat) : SystemState × Bool :=
  match σ.reqs.find? (·.id == reqId) with
  | none => (σ, false)
  | some r =>
    if !decide (∀ i ∈ List.range σ.stages.length, i ∈ r.matStages) then
      (σ, false)
    else
      let stages' := σ.stages.map fun st =>
        match st.seqs.find? (·.reqId == reqId) with
        | none => st
        | some q =>
          let fresh := (newLIDs.filter (fun b => !decide (b ∈ st.cached))).eraseDups.take q.suffix
          let reclaimed := q.suffix - fresh.length
          { st with
            freeBlocks := st.freeBlocks + reclaimed
            cached := st.cached ++ fresh
            seqs := st.seqs.filter (·.reqId != reqId) }
      ({ σ with stages := stages', reqs := σ.reqs.filter (·.id != reqId) }, true)

/-- `evictStage` evicts `lid` from stage `stageIdx` if it is cached, unleased,
not shared by an active sequence, and not escrowed as a victim. -/
def SystemState.evictStage (σ : SystemState) (stageIdx lid : Nat) : SystemState × Bool :=
  match σ.stages[stageIdx]? with
  | none => (σ, false)
  | some st =>
    if decide (lid ∈ st.cached) &&
       !decide (lid ∈ allLeased st.leases) &&
       !decide (lid ∈ allSeqShared st.seqs) &&
       !decide (lid ∈ allVictims st.escrows) then
      let st' := { st with
        freeBlocks := st.freeBlocks + 1
        cached := st.cached.filter (· != lid) }
      ({ σ with stages := updateAt stageIdx (fun _ => st') σ.stages }, true)
    else
      (σ, false)

/-- `evictTree` evicts `lid` across all stages when `lid` is unleased on every
stage. On any stage where `lid` was held as an escrowed victim, releasing the
cache retain frees 1 block and atomically converts that victim into `+1`
free-escrow unit. -/
def SystemState.evictTree (σ : SystemState) (lid : Nat) : SystemState × Bool :=
  if decide (∀ st ∈ σ.stages, lid ∉ allLeased st.leases) then
    let stages' := σ.stages.map fun st =>
      if decide (lid ∈ st.cached) then
        let freeDelta := if decide (lid ∈ allSeqShared st.seqs) then 0 else 1
        let escrows' := if decide (lid ∈ allVictims st.escrows) then
            convertVictimToFree lid st.escrows
          else
            st.escrows
        { st with
          freeBlocks := st.freeBlocks + freeDelta
          cached := st.cached.filter (· != lid)
          escrows := escrows' }
      else
        st
    ({ σ with stages := stages' }, true)
  else
    (σ, false)

/-- Events driving the WavePP state machine. -/
inductive Event where
  | admit (reqId numTokens : Nat) (matchedLIDs : List Nat)
  | materialize (reqId stageIdx : Nat)
  | cancel (reqId : Nat)
  | finish (reqId : Nat) (newLIDs : List Nat)
  | evictStage (stageIdx lid : Nat)
  | evictTree (lid : Nat)
  deriving Repr, DecidableEq

def stepEvent (σ : SystemState) : Event → SystemState
  | .admit id toks lids => (σ.admit id toks lids).1
  | .materialize id s => (σ.materializeStage id s).1
  | .cancel id => (σ.cancel id).1
  | .finish id newLIDs => (σ.finish id newLIDs).1
  | .evictStage s lid => (σ.evictStage s lid).1
  | .evictTree lid => (σ.evictTree lid).1

def runEvents (σ : SystemState) : List Event → SystemState
  | [] => σ
  | ev :: rest => runEvents (stepEvent σ ev) rest

end WavePP
