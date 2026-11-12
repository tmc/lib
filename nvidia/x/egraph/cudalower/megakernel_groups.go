package cudalower

import (
	"fmt"
	"slices"
)

// A BlockPlacement is one device's measured record of where the blocks of
// a launch land and which SMs share a resource, such as the capacity of an
// instruction cache. It is measured, not known: the zero value answers
// nothing.
type BlockPlacement struct {
	// SMOrder is the SM that each successive block of a launch lands on:
	// block b lands on SMOrder[b%len(SMOrder)].
	SMOrder []int

	// SMGroup is the sharing group of each SM, indexed by SM. SMs with
	// the same value share the resource.
	SMGroup []int
}

// check returns an error if p cannot place a block.
func (p BlockPlacement) check() error {
	if len(p.SMOrder) == 0 || len(p.SMGroup) == 0 {
		return fmt.Errorf("no measured block placement")
	}
	for _, sm := range p.SMOrder {
		if sm < 0 || sm >= len(p.SMGroup) {
			return fmt.Errorf("block placement names SM %d of %d", sm, len(p.SMGroup))
		}
	}
	for sm, g := range p.SMGroup {
		if g < 0 {
			return fmt.Errorf("block placement puts SM %d in group %d", sm, g)
		}
	}
	return nil
}

// Group returns the sharing group that block b of a launch lands in.
func (p BlockPlacement) Group(b int) (int, error) {
	if err := p.check(); err != nil {
		return 0, err
	}
	if b < 0 {
		return 0, fmt.Errorf("block %d", b)
	}
	return p.SMGroup[p.SMOrder[b%len(p.SMOrder)]], nil
}

// StageGroups returns, for each sharing group of p that a block of m lands
// in, the indices of the stages with a block there, in stage order. The
// result is indexed by group; a group no block lands in has no stages.
//
// Stages in one group share its resource: the code one group executes in a
// step is the code of those stages together, not of the whole megakernel
// and not of one stage. StageGroups assumes that m is launched alone and
// that its blocks land as p records, which holds only for the device and
// conditions p was measured under. It refuses to answer without a record.
func (m Megakernel) StageGroups(p BlockPlacement) ([][]int, error) {
	if err := p.check(); err != nil {
		return nil, fmt.Errorf("megakernel %s: stage groups: %w", m.Name, err)
	}
	groups := make([][]int, slices.Max(p.SMGroup)+1)
	for i, st := range m.Stages {
		if st.BlockBase < 0 || st.Blocks < 0 {
			return nil, fmt.Errorf("megakernel %s: stage groups: stage %d has blocks %d+%d", m.Name, i, st.BlockBase, st.Blocks)
		}
		// Past one turn of the order every group the stage can reach is reached.
		for b := st.BlockBase; b < st.BlockBase+min(st.Blocks, len(p.SMOrder)); b++ {
			g := p.SMGroup[p.SMOrder[b%len(p.SMOrder)]]
			if !slices.Contains(groups[g], i) {
				groups[g] = append(groups[g], i)
			}
		}
	}
	return groups, nil
}
