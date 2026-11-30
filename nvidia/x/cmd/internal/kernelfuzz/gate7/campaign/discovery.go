package campaign

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

// FirstDiscoveryDirection is the comparison direction for FirstDiscovery.
const FirstDiscoveryDirection = Higher

// DiscoveryScore records the first-discovery score and its components. First
// lists the first discrepancy ordinals for numerical variants 1 through 3.
// Zero denotes an undiscovered variant in a validated, completed arm.
type DiscoveryScore struct {
	Value    int64
	First    [3]uint64
	Detected int
}

// FirstDiscovery derives an offline score for a completed arm. A discrepancy
// at ordinal i earns B+1-i points, where B is the requested arm budget.
// It returns a valid score only when err is nil.
//
// The caller independently validates the immutable fixture, every joined launch,
// the first discrepancy per variant, and the real lease closure against retained
// evidence. This helper checks the resulting metadata, which is not proof by
// itself. Analyze separately enforces the campaign budget and pairing rules.
func FirstDiscovery(arm Receipt, result experiment.Result) (DiscoveryScore, error) {
	if arm.Status != ValidatedSuccess || !arm.LeaseClosed ||
		!validName(arm.LeaseID) || !validDigest(arm.LeaseEvidence) {
		return DiscoveryScore{}, fmt.Errorf("unvalidated discovery arm or missing lease closure")
	}
	if !result.Complete || result.Attempted <= 0 || result.Attempted != result.Completed ||
		uint64(result.Completed) != arm.Completed || arm.Completed != arm.Requested {
		return DiscoveryScore{}, fmt.Errorf("incomplete or mismatched discovery budget")
	}
	var score DiscoveryScore
	for _, f := range result.Findings {
		if f.Input.Variant < 1 || int(f.Input.Variant) > len(score.First) ||
			f.Input.Value < -32 || f.Input.Value > 31 {
			return DiscoveryScore{}, fmt.Errorf("finding at ordinal %d outside the numerical fixture", f.Launch)
		}
		if f.Launch < 1 || uint64(f.Launch) > arm.Requested {
			return DiscoveryScore{}, fmt.Errorf("finding ordinal %d outside the arm budget", f.Launch)
		}
		if f.Want != f.Input.Reference() || f.Got == f.Want {
			return DiscoveryScore{}, fmt.Errorf("finding at ordinal %d is not a fixture discrepancy", f.Launch)
		}
		ordinal := uint64(f.Launch)
		slot := f.Input.Variant - 1
		if score.First[slot] != 0 {
			return DiscoveryScore{}, fmt.Errorf("repeated finding for variant %d", f.Input.Variant)
		}
		for _, prior := range score.First {
			if prior == ordinal {
				return DiscoveryScore{}, fmt.Errorf("repeated finding ordinal %d", ordinal)
			}
		}
		points := arm.Requested - ordinal + 1
		if points > uint64(math.MaxInt64-score.Value) {
			return DiscoveryScore{}, fmt.Errorf("first-discovery score overflows int64")
		}
		score.Value += int64(points)
		score.First[slot] = ordinal
		score.Detected++
	}
	if arm.Value != nil && *arm.Value != score.Value {
		return DiscoveryScore{}, fmt.Errorf("reported score does not match first discoveries")
	}
	return score, nil
}
