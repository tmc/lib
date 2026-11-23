// SPDX-License-Identifier: Apache-2.0

// Package ep implements a single-host and loopback Mixture-of-Experts (MoE)
// expert-parallel router with rank-deduped all-to-all dispatch and combine,
// capacity-factor overflow policies, and live Expert Parallelism Load Balancer
// (EPLB) weight shuffling.
//
// Scope and evidence boundary: this package executes on a single host using
// either the in-process [LoopbackExchange] or localhost multi-process
// [TCPExchange]. It makes no cross-node, NVLink, NVSwitch, or RDMA bandwidth
// claims. Rack-scale NVL72 Wide-EP bring-up procedures, datasheet-grounded
// cost models, and the host-emulation versus device-path checklist live in
// nvidia/x/fabric/nvl72/runbooks/wide-ep-nvl72.md.
//
// Core components:
//
//   - [Exchange], [LoopbackExchange], and [TCPExchange] provide deterministic
//     multi-rank all-to-all and point-to-point byte transport with context
//     cancellation, bounded frames, and CRC32C wire framing.
//   - [ExpertWeights] holds one sharded SwiGLU MLP expert with binary
//     marshaling for live weight transfer; [MonolithicForward] provides the
//     exact EP=1 reference oracle.
//   - [RankWorker] holds only its own rank's physical expert shards and runs
//     [RankWorker.ForwardStep] with [OverflowPolicy] capacity enforcement and
//     optional rank-deduped dispatch and combine.
//   - [PlanRebalance] and [Rebalance] invoke [moe.RebalanceExpertsGlobal] and
//     [moe.PlanExpertShuffle] and execute all three shuffle phases (local
//     copies, contention-free circle-method P2P waves, and replica fills)
//     before atomically swapping the worker's placement and local shards.
//
// Basic usage:
//
//	ex, err := ep.NewLoopbackExchange(2)
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer ex.Close()
//	cfg := ep.DefaultConfig(2, 4, 2, 8)
//	placement, _ := ep.InitialPlacement(4, 4)
//	w0, err := ep.NewRankWorker(cfg, 0, ex, placement, shardsRank0)
//	if err != nil {
//		log.Fatal(err)
//	}
//	out, stats, err := w0.ForwardStep(ctx, tokens, logits)
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package ep
