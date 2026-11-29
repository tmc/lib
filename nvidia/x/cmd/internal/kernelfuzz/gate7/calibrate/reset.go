package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

type resetWitness struct {
	ResetEntrySlot      int   `json:"reset_entry_slot"`
	CarryoverEntrySlots []int `json:"possible_carryover_entry_slots"`
}

// modelResetWitness assumes both warps follow the same stable fixture trace.
// Treat every hit block as a possible terminal, so we need no inferred order.
// Without reset only the next entry edge changes. A change away from the
// common entry slot lowers its count even if the new slot already has hits.
func modelResetWitness(kernel string, previous, next []nvbitcov.BasicBlock, nextEdges map[int]uint32) (resetWitness, error) {
	const warps = 2 // grid (2,1,1), block (32,1,1)
	for _, blocks := range [][]nvbitcov.BasicBlock{previous, next} {
		if len(blocks) == 0 || blocks[0].Offset != 0 || blocks[0].Hits != warps {
			return resetWitness{}, fmt.Errorf("reset model requires two warps entering the block at PC zero")
		}
		for i, bb := range blocks {
			if bb.BlockID != nvbitcov.BlockID(kernel, i) || (bb.Hits != 0 && bb.Hits != warps) {
				return resetWitness{}, fmt.Errorf("block %d does not fit the stable two-warp reset model", i)
			}
		}
	}
	entry, _ := sass.EdgeIndex(0, next[0].BlockID)
	if nextEdges[entry] < warps {
		return resetWitness{}, fmt.Errorf("reset model expected two entry hits in slot %d", entry)
	}

	result := resetWitness{ResetEntrySlot: entry}
	for _, bb := range previous {
		if bb.Hits == 0 {
			continue
		}
		_, prior := sass.EdgeIndex(0, bb.BlockID)
		slot, _ := sass.EdgeIndex(prior, next[0].BlockID)
		if slot == entry {
			return resetWitness{}, fmt.Errorf("terminal block %d could alias the reset entry slot %d", bb.Index, entry)
		}
		result.CarryoverEntrySlots = append(result.CarryoverEntrySlots, slot)
	}
	slices.Sort(result.CarryoverEntrySlots)
	result.CarryoverEntrySlots = slices.Compact(result.CarryoverEntrySlots)
	return result, nil
}

func writeResetModel(dir string, a, b sample, aBlocks, bBlocks []nvbitcov.BasicBlock) error {
	ab, err := modelResetWitness(kernelName, aBlocks, bBlocks, b.Feedback.Edges)
	if err != nil {
		return fmt.Errorf("A to B reset model: %w", err)
	}
	ba, err := modelResetWitness(kernelName, bBlocks, aBlocks, a.Feedback.Edges)
	if err != nil {
		return fmt.Errorf("B to A reset model: %w", err)
	}
	model := struct {
		Assumption string       `json:"assumption"`
		AB         resetWitness `json:"a_to_b"`
		BA         resetWitness `json:"b_to_a"`
	}{"two warps with stable matching intra-launch traces; only entry edge changes on carryover", ab, ba}
	data, err := json.MarshalIndent(model, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "reset-model.json"), append(data, '\n'), 0o600)
}
