package qualify

import (
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// ErrNoConcurrencyFact is why a staged candidate is not priced: the cost
// model prices launches one at a time on the whole device, and has no
// record of what launches that overlap on disjoint shares of it cost.
var ErrNoConcurrencyFact = errors.New("no concurrency fact for this device")

// ErrStagedMegakernel is why a persistent megakernel candidate is not
// staged: its stages are one launch, co-resident on every SM, and cannot
// be bound to disjoint pools.
var ErrStagedMegakernel = errors.New("staged megakernel not supported")

// StagedCandidates returns c's plan staged over steps [lo, hi) in each
// way [cudalower.Plan.Stagings] enumerates for space, as candidates that
// share c's plan and expression and sign distinctly
// ([ComputeStagedPlanSignature]). They are not priced; see
// [RankStructuralBeam].
func StagedCandidates(c StructuralBeamCandidate, lo, hi int, space cudalower.StagingSpace) ([]StructuralBeamCandidate, error) {
	switch {
	case c.Plan == nil:
		return nil, errors.New("staged candidates: nil plan")
	case c.Megakernel != nil:
		return nil, fmt.Errorf("staged candidates %s: %w", c.Handle(), ErrStagedMegakernel)
	case !c.Staging.IsZero():
		return nil, fmt.Errorf("staged candidates %s: already staged as %v", c.Handle(), c.Staging)
	}
	stagings, err := c.Plan.Stagings(lo, hi, space)
	if err != nil {
		return nil, fmt.Errorf("staged candidates %s: %w", c.Handle(), err)
	}
	out := make([]StructuralBeamCandidate, len(stagings))
	for i, s := range stagings {
		sc := cloneBeamCandidate(c)
		sc.Name = fmt.Sprintf("%s_staged%d", c.Handle(), i+1)
		sc.Staging = s
		sc.PlanSignature = ComputeStagedPlanSignature(sc.Plan, nil, s)
		sc.EstimatedNs = 0
		sc.StepProposals = nil
		out[i] = sc
	}
	return out, nil
}

// RankStructuralBeam orders beam by estimated time, fastest first, ties
// broken by signature. A staged candidate is declined with the reason
// [ErrNoConcurrencyFact] instead of being ranked: it is never given a time
// and never ties with a priced one. A candidate whose time is not positive
// is declined as unpriced. [RankStructuralBeamPriced] ranks staged
// candidates where a kernelrank model has the records to.
func RankStructuralBeam(beam []StructuralBeamCandidate) (ranked []StructuralBeamCandidate, declined []RejectedBeamCandidate) {
	for _, c := range beam {
		switch {
		case !c.Staging.IsZero():
			declined = append(declined, RejectedBeamCandidate{Candidate: c, Reasons: []string{ErrNoConcurrencyFact.Error()}})
		case !(c.EstimatedNs > 0):
			declined = append(declined, RejectedBeamCandidate{Candidate: c, Reasons: []string{fmt.Sprintf("unpriced: estimated %v ns", c.EstimatedNs)}})
		default:
			ranked = append(ranked, c)
		}
	}
	slices.SortStableFunc(ranked, compareBeamCandidates)
	return ranked, declined
}

func cloneStaging(s cudalower.Staging) cudalower.Staging {
	out := s
	out.Segments = slices.Clone(s.Segments)
	for i := range out.Segments {
		out.Segments[i].Steps = slices.Clone(s.Segments[i].Steps)
	}
	return out
}
