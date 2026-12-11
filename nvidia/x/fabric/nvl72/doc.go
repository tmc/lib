// Package nvl72 emits multi-GPU NVLink 5 and NVLink 6 symmetric-memory
// collective kernels, 72-rank Wide Expert Parallelism (Wide-EP) pipelines,
// O(1) NVSwitch multicast barriers, and 4-tier GB200 NVL72, GB300 NVL72
// and Vera Rubin NVL72 rack and pod planners. The planners' hardware
// figures cite NVIDIA's product pages (see wide_ep.go, pod.go and
// vera_rubin_nvl72.go), per GPU through cudadevicetable; a figure no source
// states is absent, and the planner that needs it declines or takes it
// from the caller. No source gives a Rubin Ultra NVL576's figures, so
// nothing here plans one.
//
// Kernels emitted by this package compile for Hopper (sm_90a), Blackwell
// (sm_100a, sm_103a), and Vera Rubin (sm_107a, sm_107f) with nvcc or NVRTC and
// run on the CPU under the cudahostemu multi-rank host emulator, except the
// Wide-EP pipeline, which runs under host emulation only:
//
//   - [AllReduceResidualRMSNorm] fuses in-switch multimem.ld_reduce across
//     ranks with residual addition and RMSNorm in a single kernel launch.
//
//   - [NVLinkMoECombine] gathers routed expert outputs directly from peer
//     NVLink symmetric memory and applies router-weighted Top-K combination.
//
//   - [NVL72WideEP] bundles the 4-stage 72-GPU / 18-tray Wide-EP pipeline
//     ([NVL72WideEPPlan], [NVL72WideEPDispatch], [NVL72WideEPExpertScale],
//     [NVL72WideEPCombine]) synchronized by multicast barriers, with Grace
//     LPDDR5X NVLink-C2C cold-expert fallback. It runs under host emulation
//     only; see Wide-EP device path below.
//
//   - [EstimateNVL72WideEP] models single-rack 3-tier traffic and Two-Batch
//     Overlap (TBO) across HBM3e (8 TB/s), NVLink 5 (1.8 TB/s per GPU), and
//     Grace NVLink-C2C (the superchip's 900 GB/s), as bytes over bandwidth.
//
//   - [EstimateMultiRackPodEP] models the 4-tier GB200, GB300 and Vera
//     Rubin NVL72 multi-rack pod hierarchy with rack-deduped two-stage
//     All-to-All dispatch and Two-Batch Overlap. GB300's ConnectX-8 gives
//     800 Gb/s per GPU and the Vera Rubin NVL72 1.8 Tb/s; no source gives
//     GB200's scale-out bandwidth, so GB200 is refused above one rack.
//
//   - [CompileRackEPMegakernel] joins the pod estimate, the Wide-EP stages,
//     the C2C cold-expert model and TBO CTA partitioning into one
//     persistent megakernel, with one CTA per SM from cudadevicetable.
//
//   - [RubinAllReduceResidualRMSNorm] emits an sm_107f
//     multimem.ld_reduce all-reduce fused with residual RMSNorm.
//
//   - [NVL72KVPageTransfer] streams paged KV or compressed MLA latent cache
//     pages from prefill ranks to decode ranks over NVLink peer pointers with
//     system-scope release/acquire ordering and optional C2C staging.
//
//   - [PlanPDDisaggregation] selects optimal prefill/decode rack and GPU splits
//     under TTFT and TPOT SLAs across GB200 and GB300 pods with this
//     package's uncited model factors; [PlanPDDisaggregationRates] takes
//     them from the caller, as a Vera Rubin NVL72 needs.
//
//   - [ComputeRoutingPlan] routes MoE tokens (DeepSeek-V3 sigmoid with
//     selection-only bias, softmax, or Sinkhorn-Knopp), packs TMA .gather4
//     row quads, and mirrors hot experts into shadow slots;
//     [FusedMoERouter] emits the single-kernel router, checked against it
//     under cudahostemu.
//
//   - [PlanContextParallel] schedules striped (zig-zag) ring, Ulysses, and
//     2D hybrid context-parallel causal attention with equal causal tile
//     counts per rank and step; [SimulateContextParallel] and
//     [MergeOnlineSoftmaxTiles] check it against monolithic attention, and
//     [ContextParallelRingKernel] runs the ring on emulated ranks.
//
//   - [AlgebraicCollectiveRules] and [ExtractOptimalDistSchedule] fuse
//     collectives into adjacent GEMM and RMSNorm ops in an e-graph and pick
//     the pulled multimem.ld_reduce form or the pushed per-tile switch
//     reduction by batch size under [DistCostModel]; [EvalDistExpr] checks
//     each rewrite numerically and [MultimemRMSNormKernel] emits the pull.
//
//   - [ComputeMoEBackwardCombine] computes the MoE backward combine and the
//     gate-logit gradient through normalized sigmoid gates, with traffic
//     for home-rank versus in-fabric reduction;
//     [EmitSwitchMoEBackwardEpiloguePTX] and [SwitchMoEBackwardKernel] emit
//     the pre-scaled expert epilogue.
//
//   - [DecideColdMoEPlacement] models running a cold expert in place on
//     Grace or Vera cores versus copying it to the GPU over C2C;
//     [EmitC2CSysDoorbellPTX], [AuditC2CCoherence] and [C2CDoorbellKernel]
//     emit and check a .sys-scope release/acquire doorbell between a
//     running kernel and a CPU worker.
//
//   - [EstimateTPDecode] models a tensor-parallel dense LLaMA decode step on
//     an [NVLinkFabric] ([GB300NVLink5], [GB10]): each rank's weight and KV
//     streaming plus 2·layers+1 all-reduces priced by
//     [NVLinkFabric.AllReduceUs] (one-shot, two-shot, ring or NVLS, with
//     hop latency and link bandwidth), kernel gaps, and the effect of fusing
//     the all-reduce into the GEMM epilogue. Its outputs are modelled; only
//     the GB10 memory term is calibrated against a measured run.
//
//   - [MultimemPlan] and [NewMultimemPlan] plan PTX multimem.ld_reduce and
//     multimem.st instructions across Hopper and Blackwell multicast cliques.
//
//   - [FabricPlan], [Probe] and [FabricConfig] emit PTX fabric endpoints and
//     probe CUDA logical fabric capability.
//
//   - [CCMode] and [ModeFromNVML] classify GPU Confidential Computing, PPCIE
//     and NVLE multi-GPU domains.
//
//   - [ReadIMEX], [IMEXLinkIssues] and [VerifyNVL72IMEXDomain] parse
//     nvidia-imex-ctl JSON snapshots and check NVL72 IMEX domain readiness.
//
//   - [Topology], [Fanout] and [RunEmuFanout] describe tray-grouped rack
//     topologies, two-hop step-descriptor fan-out, and cudahostemu drills.
//
// The native gate (CUDA_NVL72_NATIVE=1 with cooperative GPU locking via
// cudatest/lock.Ensure, target CUDA_NVL72_NATIVE_ARCH or probed from the
// attached GPU) compiles emitted kernels with nvcc and runs the single-GPU
// ones; multi-rank paths run only on cudahostemu.
//
// # Wide-EP device path: not implemented
//
// The Wide-EP sources stop at an #error outside host emulation
// ([NVL72WideEPHelpers]). The device path needs, as one design:
//
//   - A real rank: a kernel parameter. eg_nvl72_rank returns 0 on the device,
//     so every GPU would compute as rank 0.
//   - cuMulticast setup that gives each kernel unicast and multicast pointer
//     pairs. Multimem stores and reductions go to the multicast address; plain
//     loads, including the barrier's spin, go to the rank's unicast mapping.
//     The emulator's barrier counter layout must then match the device's.
//   - A bounded sys-scope wait, eg_wait_ge_sys, alongside stepwait's
//     eg_wait_ge (which loads at gpu scope). The ready_sys and pp3d_p2p waits
//     in stepwait's unbounded-wait census need the same primitive.
//   - The bounded-barrier shape of the cooperative launch: a configurable
//     deadline, an abort word the host can read, and a per-rank arrival record
//     that names the rank that did not arrive.
//   - The emulator raising AbortDeadline into that abort word instead of
//     exiting the process when a rank does not arrive.
//
// Basic usage:
//
//	est, err := nvl72.EstimateMultiRackPodEP(nvl72.GenGB300, 4, 64, 4096, 8, 288)
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Println(est.TotalGPUs, est.Tier4RDMAGBps)
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package nvl72
