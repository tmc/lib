package qualify

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// PlanDescriber returns a [Describer] of a candidate's plan as it was
// compiled: its launches are [cudalower.Plan.Describe]'s, with the
// compiled resources res holds ([cudalower.CubinResources] reads them
// from the plan's cubin). poolSMs returns the SMs of the green contexts
// the candidate runs on, as they report them: one per pool of a staging,
// in pool order, and for an unstaged candidate none (the whole device) or
// the one it is confined to. A nil poolSMs describes only unstaged
// candidates, on the whole device.
//
// A step Describe cannot describe makes the candidate's description fail,
// wrapping [ErrNotDescribed], so [RankStructuralBeamPriced] declines it
// with the step's name.
func PlanDescriber(res map[string]cudalower.Resources, poolSMs func(cudalower.Staging) ([]int, error)) Describer {
	return func(c StructuralBeamCandidate) (LaunchDescription, error) {
		ls, err := c.Plan.Describe(c.Staging, res)
		if err != nil {
			return LaunchDescription{}, err
		}
		d := LaunchDescription{Launches: ls}
		switch {
		case poolSMs == nil && c.Staging.IsZero():
		case poolSMs == nil:
			return LaunchDescription{}, fmt.Errorf("staging %v: no pool SMs: %w", c.Staging, ErrNotDescribed)
		default:
			if d.PoolSMs, err = poolSMs(c.Staging); err != nil {
				return LaunchDescription{}, fmt.Errorf("staging %v: pool SMs: %w", c.Staging, err)
			}
		}
		return d, nil
	}
}
