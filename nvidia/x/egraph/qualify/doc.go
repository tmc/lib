// Package qualify provides host-side formal and adversarial qualification gates,
// PTXAS and ABBA paired-timing autotuning, and profile-guided bottleneck
// classification and schedule refinement for GPU kernels and execution plans.
//
// Qualification combines static CUDA C++ and launcher validation, host-emulated
// concurrency and warpgroup hazard checking via [cudahostemu.CheckHazards],
// symbolic SASS equivalence verification for NVFP4 bit-routing and E4M3 scale
// conversion, agreement of a row kernel's CUDA C++ and Tile IR module with a
// float64 reference of the kernel (host-side only; see
// [QualificationReceipt.TileIRAgreement]), and Blackwell sm_100a Tensor Memory (TMEM) trace verification via
// [cudatmem.VerifyTrace].
//
// Deterministic mode: [AuditPTXDeterminism] flags floating-point add
// reductions through atomics and timer-derived stochastic-rounding bits in
// PTX; [AuditSchedule] and [BatchInvarianceCheck] check that a reduction
// schedule gives a row the same bits at every batch size and split count;
// [EmitDeterministicStochasticRoundPTX] emits cvt.rs rounding keyed by a
// [Philox4x32] counter, and [DeterministicCUDA] is its CUDA C++ twin.
//
// Silent data corruption: [VerifyTileABFT] checks a GEMM tile with row and
// column checksums against a tolerance that bounds every FP32 accumulation
// order, and locates a corrupted element; [EmitABFTAndWatchdogPTX] emits the
// Tensor Memory epilogue check, a %globaltimer-bounded mbarrier wait and a
// [FaultRecord] ring writer.
//
// Power pacing: [AnalyzePowerTransient] models the dI/dt step of a
// megakernel's clusters entering their Tensor Core phase together and the
// inductive droop it causes; [SolveOptimalPacing] picks the cheapest
// nanosleep stagger that keeps the modeled droop under a limit, and
// [EmitPowerPacedProloguePTX] emits it.
//
// Cross-target equivalence: [ProveCrossISAEquivalence] enumerates every
// multiply-accumulate of an NVFP4 GEMM as lowered for sm_90a (wgmma, with
// the [bitopt] FP4 decode), sm_100a, sm_103a and sm_107a (tcgen05 with
// Tensor Memory) and sm_120a and sm_121a (mma.sync), using the instruction
// layouts in [cudahostemu] and [tcgen05], and checks that each computes
// every scaled term exactly once; [VerifyAllTargetISAs] runs it against
// sm_90a for all six targets.
//
// Decode attention: [QualifyDecodeAttention] plans a
// [cudalower.DecodeAttention] step with the cost model, checks the emulated
// kernel at that split against a float64 reference, and returns a
// [DecodeAttentionReceipt] whose [DecodeAttentionReceipt.SpanAttributes]
// put the plan's signature and modeled time on the launch's span.
//
// Performance regressions: [Roofline] places measured kernels under a
// measured bandwidth and compute ceiling, and [CompareRuns] flags kernels
// whose median duration rose past a threshold with a significant sign
// test, refusing a baseline measured against a different ceiling.
//
// In-kernel trace calibration: [InstrumentMegakernelWithIKET] instruments a
// persistent [cudalower.Megakernel] with [iket.Header] probes and an inter-stage
// [iket.DAG]; [QualifyCandidateIKETTrace] and [FilterCandidatesByIKETDAG]
// reject candidates whose [iket.Trace] violates producer-consumer barrier
// order ([ErrIKETDAGViolation]); and [BuildMegakernelRegionBindings] and
// [CalibratedCostModel.ObserveIKETTrace] feed sub-kernel region durations and
// incoming barrier wait gaps into [CalibratedCostModel.Observe] for
// [ExtractCalibratedStructuralBeam] (native-qualified on NVIDIA GB10 sm_121a,
// driver 580.173.02, CUDA 13.4: 258,704.0 ns -> 9,040.0 ns, 28.62x; and on
// NVIDIA L4 sm_89, driver 580.178.04, CUDA 13.2: 260,096.0 ns -> 9,216.0 ns,
// 28.22x).
//
// Staged candidates: [StagedCandidates] turns a beam candidate into one
// candidate per legal [cudalower.Staging] of a plan region, each signed by
// [ComputeStagedPlanSignature]. The cost model prices launches one at a
// time, so [RankStructuralBeam] declines every staged candidate with
// [ErrNoConcurrencyFact] rather than ranking it.
//
// [RankStructuralBeamPriced] instead prices every candidate, staged or
// not, with one kernelrank model, through [KernelrankCandidate]. A plan
// and its staging do not state what a kernelrank candidate needs, so the
// caller's [Describer] must supply it, and a candidate it leaves anything
// out of is declined with [ErrNotDescribed]:
//
//   - The SMs of each pool. A staging counts a pool's share in SM groups
//     and names no device; how many SMs a group holds is the device's,
//     and the SMs are what the pool's green context reported.
//   - Each launch's work, split as kernelrank prices it: bytes read and
//     written, the working set, and FLOPs on tensor cores (with their
//     precision) apart from the rest. [cudalower.PlanKernel.Workload]
//     gives one byte count and one FLOP count, which is not that split.
//   - Each launch's geometry and compiled resources: grid, block,
//     registers, static shared memory and frame bytes, as the compiled
//     kernel has them. A plan records none of them.
//
// Nothing in this package describes the production kernels yet.
package qualify
