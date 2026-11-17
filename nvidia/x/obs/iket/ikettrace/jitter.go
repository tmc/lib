package ikettrace

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// ABBAStep records one trial step in an ABBA counterbalanced benchmark comparing
// arm "A" (for example, CUDA Graph replay) against arm "B" (for example, eager
// stream launch).
type ABBAStep struct {
	Trial int
	Arm   string
	Trace *Trace
}

// CompareReplayJitterABBA validates that steps follow a counterbalanced ABBA
// schedule ("A", "B", "B", "A" repeated for each 4-step quartet) and computes
// per-region device-span median, interquartile range (IQR = Q75 - Q25), and a
// two-sided exact binomial sign test across paired (A, B) trials.
func CompareReplayJitterABBA(steps []ABBAStep) (*timing.ReplayJitterReport, error) {
	if len(steps) < 4 || len(steps)%4 != 0 {
		return nil, fmt.Errorf("iket: ABBA schedule requires a positive multiple of 4 steps, got %d", len(steps))
	}

	wantQuartet := [4]string{"A", "B", "B", "A"}
	trials := make([]timing.RegionTrial, len(steps))
	hasRegion := false
	for i, st := range steps {
		wantArm := wantQuartet[i%4]
		if st.Arm != wantArm {
			return nil, fmt.Errorf("iket: step %d has arm %q, want %q for counterbalanced ABBA order", i, st.Arm, wantArm)
		}
		if st.Trace == nil {
			return nil, fmt.Errorf("iket: step %d has nil IKET trace", i)
		}
		if err := st.Trace.Validate(); err != nil {
			return nil, fmt.Errorf("iket: step %d invalid trace: %w", i, err)
		}
		regs := extractRegionDurationsNs(st.Trace)
		if len(regs) > 0 {
			hasRegion = true
		}
		trials[i] = timing.RegionTrial{
			Trial:   st.Trial,
			Arm:     st.Arm,
			Regions: regs,
		}
	}
	if !hasRegion {
		return nil, errors.New("iket: no timed IKET ranges found across ABBA steps")
	}
	return timing.CompareRegionJitterABBA(trials)
}

func extractRegionDurationsNs(it *Trace) map[string][]float64 {
	out := make(map[string][]float64)
	collect := func(l Launch) {
		for _, r := range l.Ranges {
			name := it.StringTable[r.RangeNameIdx]
			out[name] = append(out[name], float64(r.EndTs-r.StartTs))
		}
	}
	for _, l := range it.Launches {
		collect(l)
	}
	for _, gls := range it.GraphLaunches {
		for _, l := range gls {
			collect(l)
		}
	}
	return out
}
