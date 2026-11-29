package gate7

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

// Feedback contains the basic-block and edge hit counts for one launch.
// Block counts are indexed by CFG position. Edges contains only nonzero slots.
type Feedback struct {
	Blocks []uint64
	Edges  map[int]uint32
}

// LaunchFeedback subtracts previous from current after exactly one launch of
// kernel. A nil previous snapshot denotes a fresh output with no prior launches.
// Both snapshots must come from the same dedicated producer; LaunchFeedback
// cannot establish producer identity from the NVBit format.
func LaunchFeedback(kernel string, previous, current *nvbitcov.CoverageMap) (Feedback, error) {
	now, err := singleKernel(current, kernel)
	if err != nil {
		return Feedback{}, fmt.Errorf("current snapshot: %w", err)
	}
	var before *nvbitcov.KernelCoverage
	if previous != nil {
		before, err = singleKernel(previous, kernel)
		if err != nil {
			return Feedback{}, fmt.Errorf("previous snapshot: %w", err)
		}
		if before.ID != now.ID || len(before.Blocks) != len(now.Blocks) {
			return Feedback{}, fmt.Errorf("kernel %q changed identity or block count", kernel)
		}
	}

	var launches uint64
	if before != nil {
		launches = before.Launches
	}
	if now.Launches <= launches || now.Launches-launches != 1 {
		return Feedback{}, fmt.Errorf("kernel %q launch count advanced from %d to %d, want exactly one launch", kernel, launches, now.Launches)
	}

	out := Feedback{Blocks: make([]uint64, len(now.Blocks)), Edges: make(map[int]uint32)}
	live := false
	for i, block := range now.Blocks {
		var hits uint64
		if before != nil {
			prior := before.Blocks[i]
			hits = prior.Hits
			prior.Hits = block.Hits
			if prior != block {
				return Feedback{}, fmt.Errorf("kernel %q block %d changed metadata", kernel, i)
			}
		}
		if block.Hits < hits || block.Hits == math.MaxUint64 {
			return Feedback{}, fmt.Errorf("kernel %q block %d counter decreased or saturated", kernel, i)
		}
		out.Blocks[i] = block.Hits - hits
		live = live || out.Blocks[i] != 0
	}
	if !live {
		return Feedback{}, fmt.Errorf("kernel %q launch has no new basic-block hits", kernel)
	}
	// Parse leaves omitted EDGE records at zero. Scan every slot so a
	// missing prior counter is checked for regression as well.
	for i, hits := range current.Edges {
		var prior uint32
		if previous != nil {
			prior = previous.Edges[i]
		}
		if hits < prior || hits == math.MaxUint32 {
			return Feedback{}, fmt.Errorf("edge slot %d counter decreased or saturated", i)
		}
		if hits > prior {
			out.Edges[i] = hits - prior
		}
	}
	return out, nil
}

func singleKernel(snapshot *nvbitcov.CoverageMap, name string) (*nvbitcov.KernelCoverage, error) {
	if snapshot == nil || len(snapshot.Kernels) != 1 || snapshot.Kernels[0] == nil {
		return nil, fmt.Errorf("want one instrumented kernel %q", name)
	}
	kernel := snapshot.Kernels[0]
	if name == "" || kernel.Name != name || kernel.Degenerate || len(kernel.Blocks) == 0 {
		return nil, fmt.Errorf("want nondegenerate CFG for kernel %q, got %q", name, kernel.Name)
	}
	for i, block := range kernel.Blocks {
		if block.Index != i || block.InstrCount <= 0 {
			return nil, fmt.Errorf("kernel %q has invalid metadata for block %d", name, i)
		}
	}
	return kernel, nil
}
