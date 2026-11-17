package rank

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

// DescribePlan returns the launches of p's steps as a [Candidate] states them,
// one per step in plan order: each step's kernel and launch shape, its compiled
// resources and text size from res (as [lower.CubinResources] reads them from
// the cubin the plan was compiled to), and its work. A step that s stages is
// launched once per microbatch, over that microbatch's rows; its launch is one
// microbatch's and its Work covers them all. Count, SMs, Overlap and Follows
// are left zero, for the caller to set from how the plan runs.
//
// A step whose work [lower] does not derive, or whose kernel res does not hold,
// is an error naming it that wraps [lower.ErrNotDescribed].
func DescribePlan(p *lower.Plan, s lower.Staging, res map[string]lower.Resources) ([]Launch, error) {
	count := make([]int, len(p.Kernels))
	for i := range count {
		count[i] = 1
	}
	if !s.IsZero() {
		lo, hi := s.Region()
		if lo < 0 || hi > len(p.Kernels) || s.Microbatches < 1 {
			return nil, fmt.Errorf("describe %s: staging %v of %d steps: %w", p.Name, s, len(p.Kernels), lower.ErrStagingShape)
		}
		for i := lo; i < hi; i++ {
			count[i] = s.Microbatches
		}
	}
	ls := make([]Launch, len(p.Kernels))
	for i, k := range p.Kernels {
		l, err := describePlanKernel(k, count[i], res)
		if err != nil {
			return nil, fmt.Errorf("describe %s: step %d: %w", p.Name, i, err)
		}
		ls[i] = l
	}
	return ls, nil
}

func describePlanKernel(k lower.PlanKernel, count int, res map[string]lower.Resources) (Launch, error) {
	l, r, kw, err := k.DescribeStep(count, res)
	if err != nil {
		return Launch{}, err
	}
	w := kernelWorkToRank(kw)
	return Launch{
		Kernel:        l.Kernel,
		Grid:          [3]uint32{uint32(l.Grid[0]), uint32(l.Grid[1]), uint32(l.Grid[2])},
		Block:         [3]uint32{uint32(l.Block[0]), uint32(l.Block[1]), uint32(l.Block[2])},
		DynamicShared: l.DynamicShared,
		Registers:     &r.Registers,
		StaticShared:  &r.StaticShared,
		FrameBytes:    &r.FrameBytes,
		CodeBytes:     &r.CodeBytes,
		Work:          &w,
	}, nil
}

// PlanKernelWork returns the work of one launch of k over its rows; see
// [DescribePlan]. Its derivation says what was counted.
func PlanKernelWork(k lower.PlanKernel) (Work, error) {
	kw, err := k.WorkCounts(1)
	if err != nil {
		return Work{}, err
	}
	return kernelWorkToRank(kw), nil
}

func planKernelWorkCounts(k lower.PlanKernel, count int) (Work, error) {
	kw, err := k.WorkCounts(count)
	if err != nil {
		return Work{}, err
	}
	return kernelWorkToRank(kw), nil
}

func kernelWorkToRank(kw lower.KernelWork) Work {
	return Work{
		ReadBytes:       kw.ReadBytes,
		WriteBytes:      kw.WriteBytes,
		WorkingSetBytes: kw.WorkingSetBytes,
		ScalarFLOPs:     kw.ScalarFLOPs,
		Derivation:      kw.Derivation,
	}
}
