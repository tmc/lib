------------------------- MODULE WavePPEscrow -------------------------
(* TLA+ specification of WavePP multi-stage prefix-cache admission:
   monotone endpoint reconciliation bounds, per-stage capacity escrow,
   victim-substitution conservation, non-OOM materialization, cancellation,
   finish, and cache eviction.

   Checked against live Go Coordinator traces using github.com/tmc/fuzztape/tlaplus.
   Observed variables: free, freeEsc, victims (per-stage Snapshot counts).
   Ghost variable: reqs (admitted request endpoints, suffix needs, materialized sets). *)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Stages,     \* set of stage indices 0 .. P-1
    BlockSize,  \* tokens per KV block (B >= 1)
    Total,      \* [s \in Stages |-> total blocks on stage s]
    Floor       \* [s \in Stages |-> capacity floor on stage s]

ASSUME
    /\ BlockSize >= 1
    /\ Stages # {}
    /\ \A s \in Stages : Total[s] >= 1 /\ 0 <= Floor[s] /\ Floor[s] <= Total[s]

VARIABLES
    free,       \* [s \in Stages |-> BlockAllocator_s.NumFreeBlocks()] (observed)
    freeEsc,    \* [s \in Stages |-> reserved free blocks on stage s]   (observed)
    victims,    \* [s \in Stages |-> escrowed cached victims on s]     (observed)
    reqs        \* [id |-> [tokens, endpoint, suffix, mat]]            (ghost)

vars == <<free, freeEsc, victims, reqs>>

MaxReuse(toks) ==
    IF toks <= 1 THEN 0 ELSE (toks - 1) \div BlockSize

SuffixBlocks(toks, e) ==
    LET rem == toks - e * BlockSize
    IN IF rem <= 0 THEN 0 ELSE (rem + BlockSize - 1) \div BlockSize

RECURSIVE SumOver(_, _)
SumOver(S, f) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN f[x] + SumOver(S \ {x}, f)

UnmatReqs(rs, s) == {r \in DOMAIN rs : s \notin rs[r].mat}

AdmittedNeed(rs, s) ==
    SumOver(UnmatReqs(rs, s), [r \in DOMAIN rs |-> rs[r].suffix])

ReconcileBound(toks, e, rounds) ==
    /\ 0 <= e
    /\ e <= MaxReuse(toks)
    /\ 1 <= rounds
    /\ rounds <= MaxReuse(toks) + 1

EscrowInvariant(f, fe, v, rs) ==
    /\ \A s \in Stages :
        /\ 0 <= f[s] /\ f[s] <= Total[s]
        /\ 0 <= fe[s] /\ 0 <= v[s]
        /\ f[s] >= Floor[s] + fe[s]
        /\ fe[s] + v[s] = AdmittedNeed(rs, s)
        /\ f[s] + v[s] >= Floor[s] + AdmittedNeed(rs, s)
    /\ \A r \in DOMAIN rs :
        /\ 0 <= rs[r].endpoint
        /\ rs[r].endpoint <= MaxReuse(rs[r].tokens)
        /\ rs[r].suffix = SuffixBlocks(rs[r].tokens, rs[r].endpoint)
        /\ rs[r].mat \subseteq Stages

Init ==
    /\ free = Total
    /\ freeEsc = [s \in Stages |-> 0]
    /\ victims = [s \in Stages |-> 0]
    /\ reqs = <<>>
    /\ EscrowInvariant(free, freeEsc, victims, reqs)

\* Admit commits request id with reconciled endpoint e in rounds <= B_max + 1.
\* Physical free blocks are unchanged; per-stage total escrow (freeEsc + victims)
\* increases by exact SuffixBlocks(toks, e) even if victim substitution shifts
\* existing owners between freeEsc and victims.
Admit(id, toks, e, rounds) ==
    /\ id \notin DOMAIN reqs
    /\ toks >= 1
    /\ ReconcileBound(toks, e, rounds)
    /\ LET need == SuffixBlocks(toks, e) IN
        /\ \A s \in Stages :
            /\ free'[s] = free[s]
            /\ freeEsc'[s] >= 0 /\ victims'[s] >= 0
            /\ freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s] + need
            /\ free'[s] >= Floor[s] + freeEsc'[s]
        /\ reqs' = [k \in DOMAIN reqs \cup {id} |->
                    IF k = id
                    THEN [tokens |-> toks, endpoint |-> e, suffix |-> need, mat |-> {}]
                    ELSE reqs[k]]
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

\* Materialize consumes reqs[id]'s escrow on stage (evicting its reserved victims
\* and allocating need blocks). Unreserved free blocks (free - freeEsc) on stage
\* are conserved exactly, and other stages are unchanged.
Materialize(id, stage) ==
    /\ id \in DOMAIN reqs
    /\ stage \in Stages
    /\ stage \notin reqs[id].mat
    /\ LET need == reqs[id].suffix IN
        /\ freeEsc'[stage] <= freeEsc[stage]
        /\ victims'[stage] <= victims[stage]
        /\ freeEsc'[stage] + victims'[stage] = freeEsc[stage] + victims[stage] - need
        /\ free'[stage] + victims'[stage] = free[stage] + victims[stage] - need
        /\ free'[stage] - freeEsc'[stage] = free[stage] - freeEsc[stage]
        /\ \A s \in Stages \ {stage} :
            /\ free'[s] = free[s]
            /\ freeEsc'[s] = freeEsc[s]
            /\ victims'[s] = victims[s]
    /\ reqs' = [k \in DOMAIN reqs |->
                IF k = id
                THEN [tokens |-> reqs[k].tokens,
                      endpoint |-> reqs[k].endpoint,
                      suffix |-> reqs[k].suffix,
                      mat |-> reqs[k].mat \cup {stage}]
                ELSE reqs[k]]
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

AdvanceWave(id, stage) ==
    /\ id \in DOMAIN reqs
    /\ stage \in reqs[id].mat
    /\ UNCHANGED vars

\* Finish requires all stages materialized. Freeing the sequence (and any RadixTree
\* auto-eviction converting victims -> freeEsc) preserves total escrow of other
\* requests and never decreases unreserved free blocks.
Finish(id) ==
    /\ id \in DOMAIN reqs
    /\ reqs[id].mat = Stages
    /\ \A s \in Stages :
        /\ victims'[s] <= victims[s]
        /\ freeEsc'[s] >= freeEsc[s]
        /\ freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s]
        /\ free'[s] >= free[s] + (freeEsc'[s] - freeEsc[s])
    /\ reqs' = [k \in DOMAIN reqs \ {id} |-> reqs[k]]
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

\* Cancel handles any partial or full materialization state: materialized stages
\* free their sequences; unmaterialized stages release exact reqs[id].suffix escrow.
Cancel(id) ==
    /\ id \in DOMAIN reqs
    /\ \A s \in Stages :
        IF s \in reqs[id].mat THEN
            /\ free'[s] >= free[s]
            /\ freeEsc'[s] = freeEsc[s]
            /\ victims'[s] = victims[s]
        ELSE
            /\ free'[s] = free[s]
            /\ freeEsc'[s] <= freeEsc[s]
            /\ victims'[s] <= victims[s]
            /\ freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s] - reqs[id].suffix
    /\ reqs' = [k \in DOMAIN reqs \ {id} |-> reqs[k]]
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

\* EvictStage evicts ev >= 1 unpinned, un-escrowed cached blocks from stage.
EvictStage(stage, ev) ==
    /\ stage \in Stages
    /\ ev >= 1
    /\ free'[stage] = free[stage] + ev
    /\ \A s \in Stages \ {stage} : free'[s] = free[s]
    /\ UNCHANGED <<freeEsc, victims, reqs>>
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

\* EvictTree evicts unpinned leaves from the shared RadixTree; any evicted victim
\* atomically frees 1 block and converts 1 victim escrow into 1 freeEsc.
EvictTree ==
    /\ \A s \in Stages :
        /\ victims'[s] <= victims[s]
        /\ freeEsc'[s] >= freeEsc[s]
        /\ freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s]
        /\ free'[s] >= free[s] + (freeEsc'[s] - freeEsc[s])
    /\ UNCHANGED reqs
    /\ EscrowInvariant(free', freeEsc', victims', reqs')

=======================================================================
