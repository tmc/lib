package qualify

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// ErrNotDescribed is why a candidate is not priced by a kernelrank model:
// there is no [Describer], or the description leaves out what a kernelrank
// candidate needs. A plan states neither, so nothing here fills them in.
// It is [cudalower.ErrNotDescribed], with which a plan step that
// [cudalower.Plan.Describe] cannot describe is refused.
var ErrNotDescribed = cudalower.ErrNotDescribed

// A LaunchDescription says how a candidate's plan runs on one device: what
// a [kernelrank.Candidate] needs and a [cudalower.Plan] does not state.
type LaunchDescription struct {
	// Launches holds one launch per kernel of the plan, in plan order:
	// its Kernel, Grid and Block, compiled resources (Registers,
	// StaticShared, FrameBytes) and Work over every time it runs in a
	// sample. For a step a staging runs, the launch is one microbatch's
	// and its Work covers all the microbatches. Count, SMs and Overlap
	// are left zero: the conversion sets them from the staging. So is
	// Follows, for the first launch of a segment on another pool.
	Launches []kernelrank.Launch

	// PoolSMs holds the SMs each pool's green context reported, in pool
	// order: pool i runs segment i, and with ShareEnds the last segment
	// runs on pool 0. For an unstaged candidate it is empty, for the
	// whole device, or holds the one green context the plan runs on.
	PoolSMs []int
}

// A Describer describes a candidate's launches. It is the caller's: a
// staging counts its pools' shares in SM groups and names no device, and
// a plan records no compiled resources and no work split by kind.
type Describer func(c StructuralBeamCandidate) (LaunchDescription, error)

// KernelrankCandidate returns c as a [kernelrank.Candidate], from the
// launches describe gives it. The steps of c's staging become staged
// launches that run once per microbatch on their segment's pool, and the
// first launch of each segment on another pool follows by
// [kernelrank.EventWait]; the other launches run once each. An error
// wraps [ErrNotDescribed] when describe is nil or leaves out a field the
// conversion does not set.
func KernelrankCandidate(c StructuralBeamCandidate, describe Describer) (kernelrank.Candidate, error) {
	fail := func(format string, args ...any) (kernelrank.Candidate, error) {
		return kernelrank.Candidate{}, fmt.Errorf("kernelrank candidate %s: %s: %w", c.Handle(), fmt.Sprintf(format, args...), ErrNotDescribed)
	}
	switch {
	case c.Plan == nil:
		return kernelrank.Candidate{}, fmt.Errorf("kernelrank candidate %s: nil plan", c.Handle())
	case c.Megakernel != nil:
		return kernelrank.Candidate{}, fmt.Errorf("kernelrank candidate %s: a megakernel is one launch, not the plan's", c.Handle())
	case describe == nil:
		return fail("no describer")
	}
	desc, err := describe(c)
	if err != nil {
		return kernelrank.Candidate{}, fmt.Errorf("kernelrank candidate %s: describe: %w", c.Handle(), err)
	}
	if len(desc.Launches) != len(c.Plan.Kernels) {
		return fail("%d launches described for %d kernels", len(desc.Launches), len(c.Plan.Kernels))
	}
	s := c.Staging
	pools := 0
	if !s.IsZero() {
		pools = s.Pools()
	}
	switch {
	case pools > 0 && len(desc.PoolSMs) != pools:
		return fail("SMs of %d pools described for a staging of %d", len(desc.PoolSMs), pools)
	case pools == 0 && len(desc.PoolSMs) > 1:
		return fail("SMs of %d pools described for an unstaged plan", len(desc.PoolSMs))
	}
	for i, n := range desc.PoolSMs {
		if n < 1 {
			return fail("pool %d: %d SMs", i, n)
		}
	}
	kc := kernelrank.Candidate{Name: c.Handle(), Launches: slices.Clone(desc.Launches)}
	for i := range kc.Launches {
		l := &kc.Launches[i]
		switch {
		case l.Kernel == "":
			return fail("launch %d: no kernel name", i)
		case slices.Contains(l.Grid[:], 0) || slices.Contains(l.Block[:], 0):
			return fail("launch %s: grid %v block %v", l.Kernel, l.Grid, l.Block)
		case l.Registers == nil || l.StaticShared == nil || l.FrameBytes == nil:
			return fail("launch %s: compiled resources (registers, static shared, frame bytes)", l.Kernel)
		case l.Work == nil || l.Work.Derivation == "":
			return fail("launch %s: work and its derivation", l.Kernel)
		case l.Count != 0 || l.SMs != 0 || l.Overlap != "":
			return fail("launch %s: count, SMs and overlap are the conversion's to set", l.Kernel)
		}
		w := *l.Work
		l.Work, l.Count = &w, 1
		if len(desc.PoolSMs) == 1 && pools == 0 {
			l.SMs = desc.PoolSMs[0]
		}
	}
	if pools > 0 {
		kc.Staging = &kernelrank.Staging{Microbatches: s.Microbatches}
		pool := func(i int) int {
			if s.ShareEnds && i == len(s.Segments)-1 {
				return 0
			}
			return i
		}
		for i, seg := range s.Segments {
			for j, step := range seg.Steps {
				if step < 0 || step >= len(kc.Launches) {
					return kernelrank.Candidate{}, fmt.Errorf("kernelrank candidate %s: segment %d: step %d of %d", c.Handle(), i, step, len(kc.Launches))
				}
				l := &kc.Launches[step]
				l.Count, l.SMs = s.Microbatches, desc.PoolSMs[pool(i)]
				if i > 0 && j == 0 && pool(i) != pool(i-1) {
					if l.Follows != "" {
						return fail("launch %s: follows by %q; it waits on another pool, by %s", l.Kernel, l.Follows, kernelrank.EventWait)
					}
					l.Follows = kernelrank.EventWait
				}
			}
			kc.Staging.Segments = append(kc.Staging.Segments, kernelrank.Segment{Pool: pool(i), Launches: slices.Clone(seg.Steps)})
		}
	}
	kc.Work = sumWork(kc.Launches)
	return kc, nil
}

// sumWork returns the sum of the launches' work, as a candidate whose
// launches each record their own states it.
func sumWork(ls []kernelrank.Launch) kernelrank.Work {
	w := kernelrank.Work{Derivation: "sum of the described launches"}
	for i, l := range ls {
		x := *l.Work
		w.ReadBytes += x.ReadBytes
		w.WriteBytes += x.WriteBytes
		w.WorkingSetBytes += x.WorkingSetBytes
		w.TensorFLOPs += x.TensorFLOPs
		w.ScalarFLOPs += x.ScalarFLOPs
		if i == 0 {
			w.TensorPrecision, w.Access = x.TensorPrecision, x.Access
		}
		if x.TensorPrecision != w.TensorPrecision {
			w.TensorPrecision = ""
		}
		if x.Access != w.Access {
			w.Access = ""
		}
	}
	return w
}

// A KernelrankPricing prices beam candidates with a kernelrank model on
// one decision's device and boundary.
type KernelrankPricing struct {
	Decision kernelrank.Decision  // device and boundary; its candidates are not read
	Predict  kernelrank.Predictor // a model's Predict, for one
	Describe Describer
}

// RankStructuralBeamPriced is [RankStructuralBeam] with every candidate,
// staged or not, priced by p's kernelrank model, so staged and unstaged
// candidates are ranked by one model. A ranked candidate's EstimatedNs is
// that price. A candidate the conversion or the model cannot price is
// declined with the reason, which names what is missing.
func RankStructuralBeamPriced(beam []StructuralBeamCandidate, p KernelrankPricing) (ranked []StructuralBeamCandidate, declined []RejectedBeamCandidate) {
	for _, c := range beam {
		ns, err := p.price(c)
		if err != nil {
			declined = append(declined, RejectedBeamCandidate{Candidate: c, Reasons: []string{err.Error()}})
			continue
		}
		rc := cloneBeamCandidate(c)
		rc.EstimatedNs = ns
		ranked = append(ranked, rc)
	}
	slices.SortStableFunc(ranked, compareBeamCandidates)
	return ranked, declined
}

func (p KernelrankPricing) price(c StructuralBeamCandidate) (float64, error) {
	if p.Predict == nil {
		return 0, fmt.Errorf("price %s: no kernelrank model", c.Handle())
	}
	kc, err := KernelrankCandidate(c, p.Describe)
	if err != nil {
		return 0, err
	}
	ns, err := p.Predict(p.Decision, kc)
	if err != nil {
		return 0, fmt.Errorf("price %s: %w", c.Handle(), err)
	}
	return ns, nil
}
