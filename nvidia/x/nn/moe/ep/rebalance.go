// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

// RebalancePlan joins the new EPLB replica placement computed by
// [moe.RebalanceExpertsGlobal] with the three-phase shuffle schedule computed
// by [moe.PlanExpertShuffle].
type RebalancePlan struct {
	Placement moe.EPLBPlacement
	Shuffle   moe.ExpertShufflePlan
}

// ShuffleStats reports the work performed on one [RankWorker] during
// [Rebalance].
type ShuffleStats struct {
	LocalCopies       int
	P2PWaves          int
	P2PTransfers      int
	P2PBytesSent      int
	P2PBytesReceived  int
	ReplicaFills      int
	UpdatedPlacement  []int32
	PredictedRankLoad []float64
}

// PlanRebalance computes the deterministic EPLB placement and three-phase
// shuffle schedule from currentPhysicalToLogical and globalCounts. Every rank
// passing the same inputs obtains the identical plan.
func PlanRebalance(currentPhysicalToLogical []int32, globalCounts []int64, cfg moe.EPLBConfig) (RebalancePlan, error) {
	if len(globalCounts) != cfg.NumRoutedExperts {
		return RebalancePlan{}, fmt.Errorf("ep: len(globalCounts) %d != NumRoutedExperts %d", len(globalCounts), cfg.NumRoutedExperts)
	}
	loads := make([]float64, len(globalCounts))
	for i, c := range globalCounts {
		if c < 0 {
			return RebalancePlan{}, fmt.Errorf("ep: globalCounts[%d] = %d must be >= 0", i, c)
		}
		loads[i] = float64(c)
	}
	placement, err := moe.RebalanceExpertsGlobal(loads, cfg)
	if err != nil {
		return RebalancePlan{}, fmt.Errorf("ep: rebalance global: %w", err)
	}
	shuffle, err := moe.PlanExpertShuffle(currentPhysicalToLogical, placement.PhysicalToLogical, cfg.EPSize)
	if err != nil {
		return RebalancePlan{}, fmt.Errorf("ep: plan expert shuffle: %w", err)
	}
	return RebalancePlan{
		Placement: placement,
		Shuffle:   shuffle,
	}, nil
}

// Rebalance computes a new balanced replica placement from globalCounts,
// executes all three phases of [moe.PlanExpertShuffle] on worker (Phase 1 local
// weight copies, Phase 2 contention-free circle-method P2P weight transfers
// over [Exchange.P2PExchange], Phase 3 local replica fills), and atomically
// swaps worker's placement table and physical shards.
//
// If any phase fails or ctx is canceled, worker retains its previous placement
// and shards untouched.
func Rebalance(ctx context.Context, worker *RankWorker, globalCounts []int64, cfg moe.EPLBConfig) (ShuffleStats, error) {
	if worker == nil {
		return ShuffleStats{}, fmt.Errorf("ep: nil RankWorker")
	}

	worker.mu.RLock()
	oldMapping := append([]int32(nil), worker.physicalToLogical...)
	slotsPerRank := worker.slotsPerRank
	origin := make([]ExpertWeights, slotsPerRank)
	for i := range worker.localShards {
		origin[i] = worker.localShards[i].Clone()
	}
	worker.mu.RUnlock()

	if cfg.EPSize != worker.cfg.WorldSize {
		return ShuffleStats{}, fmt.Errorf("ep: EPLB EPSize %d != worker WorldSize %d", cfg.EPSize, worker.cfg.WorldSize)
	}
	if cfg.NumRoutedExperts != worker.cfg.NumLogicalExperts {
		return ShuffleStats{}, fmt.Errorf("ep: EPLB NumRoutedExperts %d != worker NumLogicalExperts %d", cfg.NumRoutedExperts, worker.cfg.NumLogicalExperts)
	}
	if cfg.NumPhysicalExperts != len(oldMapping) {
		return ShuffleStats{}, fmt.Errorf("ep: EPLB NumPhysicalExperts %d != placement len %d", cfg.NumPhysicalExperts, len(oldMapping))
	}

	plan, err := PlanRebalance(oldMapping, globalCounts, cfg)
	if err != nil {
		return ShuffleStats{}, err
	}

	base := worker.rank * slotsPerRank
	oldLocal := oldMapping[base : base+slotsPerRank]
	newLocal := plan.Placement.PhysicalToLogical[base : base+slotsPerRank]

	staged := make([]ExpertWeights, slotsPerRank)
	filled := make([]bool, slotsPerRank)

	// Retain unchanged slots in place before Phase 1.
	for s := 0; s < slotsPerRank; s++ {
		if oldLocal[s] == newLocal[s] {
			staged[s] = origin[s].Clone()
			filled[s] = true
		}
	}

	stats := ShuffleStats{
		P2PWaves:          len(plan.Shuffle.P2PWaves),
		UpdatedPlacement:  append([]int32(nil), plan.Placement.PhysicalToLogical...),
		PredictedRankLoad: append([]float64(nil), plan.Placement.RankLoads...),
	}

	// Phase 1: Intra-rank local weight copies.
	for _, cp := range plan.Shuffle.LocalCopies {
		if cp.Rank != worker.rank {
			continue
		}
		if cp.SrcLocalIdx < 0 || cp.SrcLocalIdx >= slotsPerRank || cp.DstLocalIdx < 0 || cp.DstLocalIdx >= slotsPerRank {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d invalid local copy %+v", worker.rank, cp)
		}
		if origin[cp.SrcLocalIdx].LogicalID != int(cp.LogicalExpert) {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d local copy src %d holds expert %d, want %d",
				worker.rank, cp.SrcLocalIdx, origin[cp.SrcLocalIdx].LogicalID, cp.LogicalExpert)
		}
		staged[cp.DstLocalIdx] = origin[cp.SrcLocalIdx].Clone()
		filled[cp.DstLocalIdx] = true
		stats.LocalCopies++
	}

	// Phase 2: Contention-free circle-method P2P weight transfer waves.
	for wIdx, wave := range plan.Shuffle.P2PWaves {
		if err := ctx.Err(); err != nil {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d rebalance wave %d: %w", worker.rank, wIdx, err)
		}
		for _, step := range wave {
			if step.RankA != worker.rank && step.RankB != worker.rank {
				continue
			}
			if step.Bidirectional {
				var peer, srcSlot int
				var sendExp, wantExp int32
				if worker.rank == step.RankA {
					peer, srcSlot, sendExp, wantExp = step.RankB, step.SlotA, step.ExpertA, step.ExpertB
				} else {
					peer, srcSlot, sendExp, wantExp = step.RankA, step.SlotB, step.ExpertB, step.ExpertA
				}
				if origin[srcSlot].LogicalID != int(sendExp) {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d src slot %d holds expert %d, want %d",
						worker.rank, wIdx, srcSlot, origin[srcSlot].LogicalID, sendExp)
				}
				sendBytes, err := origin[srcSlot].MarshalBinary()
				if err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d marshal expert %d: %w", worker.rank, sendExp, err)
				}
				recvBytes, err := worker.exchange.P2PExchange(ctx, worker.rank, peer, sendBytes)
				if err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d p2p with rank %d: %w", worker.rank, wIdx, peer, err)
				}
				var recvWeights ExpertWeights
				if err := recvWeights.UnmarshalBinary(recvBytes); err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d unmarshal from rank %d: %w", worker.rank, wIdx, peer, err)
				}
				if recvWeights.LogicalID != int(wantExp) || recvWeights.HiddenDim != worker.cfg.HiddenDim {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d received expert %d (hidden=%d), want %d (hidden=%d)",
						worker.rank, wIdx, recvWeights.LogicalID, recvWeights.HiddenDim, wantExp, worker.cfg.HiddenDim)
				}
				placed := false
				for dst := 0; dst < slotsPerRank; dst++ {
					if !filled[dst] && newLocal[dst] == wantExp {
						staged[dst] = recvWeights
						filled[dst] = true
						placed = true
						break
					}
				}
				if !placed {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d no target slot for received expert %d", worker.rank, wIdx, wantExp)
				}
				stats.P2PTransfers++
				stats.P2PBytesSent += len(sendBytes)
				stats.P2PBytesReceived += len(recvBytes)
			} else if worker.rank == step.RankA {
				if origin[step.SlotA].LogicalID != int(step.ExpertA) {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d src slot %d holds expert %d, want %d",
						worker.rank, wIdx, step.SlotA, origin[step.SlotA].LogicalID, step.ExpertA)
				}
				sendBytes, err := origin[step.SlotA].MarshalBinary()
				if err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d marshal expert %d: %w", worker.rank, step.ExpertA, err)
				}
				if _, err := worker.exchange.P2PExchange(ctx, worker.rank, step.RankB, sendBytes); err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d p2p send to rank %d: %w", worker.rank, wIdx, step.RankB, err)
				}
				stats.P2PTransfers++
				stats.P2PBytesSent += len(sendBytes)
			} else {
				recvBytes, err := worker.exchange.P2PExchange(ctx, worker.rank, step.RankA, nil)
				if err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d p2p recv from rank %d: %w", worker.rank, wIdx, step.RankA, err)
				}
				var recvWeights ExpertWeights
				if err := recvWeights.UnmarshalBinary(recvBytes); err != nil {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d unmarshal from rank %d: %w", worker.rank, wIdx, step.RankA, err)
				}
				if recvWeights.LogicalID != int(step.ExpertB) || recvWeights.HiddenDim != worker.cfg.HiddenDim {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d received expert %d (hidden=%d), want %d (hidden=%d)",
						worker.rank, wIdx, recvWeights.LogicalID, recvWeights.HiddenDim, step.ExpertB, worker.cfg.HiddenDim)
				}
				if step.SlotB < 0 || step.SlotB >= slotsPerRank {
					return ShuffleStats{}, fmt.Errorf("ep: rank %d wave %d invalid dst slot %d", worker.rank, wIdx, step.SlotB)
				}
				staged[step.SlotB] = recvWeights
				filled[step.SlotB] = true
				stats.P2PTransfers++
				stats.P2PBytesReceived += len(recvBytes)
			}
		}
	}

	// Phase 3: Intra-rank replica fills for duplicate slots on the same rank.
	for _, fill := range plan.Shuffle.ReplicaFills {
		if fill.Rank != worker.rank {
			continue
		}
		if fill.SrcLocalIdx < 0 || fill.SrcLocalIdx >= slotsPerRank || fill.DstLocalIdx < 0 || fill.DstLocalIdx >= slotsPerRank {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d invalid replica fill %+v", worker.rank, fill)
		}
		if !filled[fill.SrcLocalIdx] || staged[fill.SrcLocalIdx].LogicalID != int(fill.LogicalExpert) {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d replica fill src %d not ready for expert %d",
				worker.rank, fill.SrcLocalIdx, fill.LogicalExpert)
		}
		staged[fill.DstLocalIdx] = staged[fill.SrcLocalIdx].Clone()
		filled[fill.DstLocalIdx] = true
		stats.ReplicaFills++
	}

	// Verify every local slot holds the exact logical expert mandated by the new placement.
	for s := 0; s < slotsPerRank; s++ {
		if !filled[s] {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d slot %d unfilled after shuffle (want expert %d)", worker.rank, s, newLocal[s])
		}
		if staged[s].LogicalID != int(newLocal[s]) {
			return ShuffleStats{}, fmt.Errorf("ep: rank %d slot %d holds expert %d, want %d", worker.rank, s, staged[s].LogicalID, newLocal[s])
		}
	}

	// Atomic placement and shard swap.
	worker.mu.Lock()
	worker.physicalToLogical = append([]int32(nil), plan.Placement.PhysicalToLogical...)
	worker.logicalToPhysical = cloneLogicalToPhysical(plan.Placement.LogicalToPhysical)
	worker.localShards = staged
	worker.mu.Unlock()

	return stats, nil
}
