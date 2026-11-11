// Package stepplan defines a step-plan e-graph intermediate representation
// with explicit schedule, spatial SM partition, and placement/sharding nodes,
// together with algebraic rewrites, a step-level exact-integer reference
// interpreter, segmented extraction, and lowering to [stepdesc.Descriptor] and
// kernel launch sequences.
//
// In a conventional serving engine, structural execution choices are scattered
// across host control flow: whether prompt chunks are mixed into decode steps
// or run sequentially is a scheduler branch, green-context SM partitioning is
// a startup stream layout, tensor-parallel or expert-parallel degree is a
// flag, and prefill/decode disaggregation is a process arrangement. Package
// stepplan represents all of those choices as explicit [egraph.ENode] terms in
// one equivalence graph so they can be rewritten, checked for token and
// KV-cache equivalence, hashed deterministically, and lowered through a single
// [Plan] contract.
//
// # Objective
//
// The system search objective is goodput at the SLO: the maximum request
// arrival rate (requests/s) at which both TTFT p99 and ITL p99 meet stated
// latency targets, where the bar in every workload cell is the better of
// examples/llama-infer and SGLang. Additive per-node costs in [LocalCostModel]
// price individual substeps for bottom-up segmented extraction
// ([egraph.ExtractSegmented]), while whole-candidate non-additive effects
// (mixed-step decode slowdown, cold-graph capture penalties outside WarmSet,
// green-context L2/DRAM contention, and cross-GPU KV transfer overhead) are
// scored post-extraction via [CandidateScorer] and [GoodputScorer], following
// the pattern of [egraph.SOLCost].
//
// # Unified Plan Contract and Live Policy Separation
//
// [Plan] is the single step-plan output type shared with Lane 72 (generated
// step plan: buckets, warm set, per-bucket kernel list, deterministic SHA-256
// [Plan.PlanHash]) and Lane 67 (SLO scheduler: explicit [ScheduleSpec],
// [PartitionSpec], and [PlacementSpec]). Restart-only structural choices that
// alter graph capture or weight sharding live in the e-graph and [Plan]. Live
// runtime policy parameters theta (step budget, admission row caps, burst
// coalesce window, dynamic PD role-switch thresholds) produce identical tokens
// under every setting and would collapse e-classes if represented as e-nodes;
// the plan therefore carries only symbolic [ThetaRef] bindings, which
// [LowerStep] resolves against a concrete [ThetaValues] snapshot when
// populating per-step descriptors.
//
// # Lowering to stepdesc.Descriptor
//
// [LowerStep] lowers each substep or spatial partition into a validated
// [stepdesc.Descriptor] (wrapped in [StepDescriptor] alongside stepplan
// extension metadata) and an ordered slice of [LaunchOp] records. The field
// mapping onto [stepdesc.Descriptor] (Lane 69 / Lane 82) and Lane 68 per-row
// records is:
//
//	StepDescriptor.Epoch            -> stepdesc.Header.Epoch
//	StepDescriptor.StepID           -> stepdesc.Header.StepID
//	StepDescriptor.DeadlineNS       -> stepdesc.Header.DeadlineNs (from ThetaValues.StepBudgetNS)
//	StepDescriptor.ActiveRanksMask  -> stepdesc.Header.ActiveRanks[0]
//	StepDescriptor.DPRankTokens     -> stepdesc.Header.RankTokens (sum equals len(Rows))
//	stepdesc.Layout of the rows     -> stepdesc.Header.GraphKey (with the partition's SMs under par_split)
//	StepDescriptor.AbortWordOffset  -> stepdesc.Header.Abort
//	!StepDescriptor.GraphKey.WarmHit -> stepdesc.Header.Flags (stepdesc.Eager)
//	StepDescriptor.Rows[i]          -> stepdesc.Descriptor.Rows[i] (Token, Pos, Slot, Seq)
//	StepDescriptor.Rows[i].EmitOutput -> stepdesc.Descriptor.Outputs
//
// Four structural step-plan fields are carried on [StepDescriptor] and
// [LoweredSubstep] outside [stepdesc.Descriptor] v1 for subsequent adoption in
// Lane 69:
//
//  1. Spatial partition SM slice ([PartitionSlice]: Stream, SMs, TotalSMs,
//     GreenContext) for concurrent green-context substeps under par(part(k), ...).
//  2. Temporal substep and layer-slice coordinates (SubstepIndex, SubstepCount,
//     LayerLo, LayerHi) for sequential substeps and pipeline layer slices.
//  3. Cross-group KV transfer descriptors ([KVTransferDesc]: SrcGroup,
//     DstGroup, SrcRank, DstRank, ReqID, StartPos, NumPos, Bytes) for
//     disaggregated prefill/decode handoff (kvxfer).
//  4. Replicated tensor-parallel participation (TPRanks, EPRanks) distinct from
//     data-parallel token partitioning: [stepdesc.Descriptor.Validate] enforces
//     that [stepdesc.Header.RankTokens] sums to len(Rows) across active ranks,
//     so for TP/EP where every rank executes all len(Rows) rows in lockstep,
//     the wire header marks rank 0 with len(Rows) while [StepDescriptor]
//     carries the full multi-rank participation mask and TP/EP degrees.
//
// # Soundness Scope Disclaimer
//
// The step-level reference interpreter ([Interpret] and [EquivalentExec])
// proves token and KV-cache state equality on small exact-integer toy-model
// instances only; it does not prove floating-point rounding equivalence, PTX
// memory ordering, or hardware timing. Collective-preserving rewrites are
// checked with [egraph.CheckCollectiveRewrite], and sharding-introduction
// rewrites are checked with [CheckShardingRewrite].
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package stepplan
