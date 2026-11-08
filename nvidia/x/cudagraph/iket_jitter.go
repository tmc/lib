package cudagraph

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// ABBAStep records one trial step in an ABBA counterbalanced benchmark comparing
// arm "A" (for example, CUDA Graph replay) against arm "B" (for example, eager
// stream launch).
type ABBAStep struct {
	Trial int
	Arm   string
	Trace *iket.Trace
}

// ABBASchedule returns a slice of 4*pairs arm labels repeating the
// counterbalanced "A", "B", "B", "A" quartet so linear clock drift and thermal
// throttling cancel across arms. It returns nil if pairs <= 0.
func ABBASchedule(pairs int) []string {
	if pairs <= 0 {
		return nil
	}
	out := make([]string, 0, 4*pairs)
	for range pairs {
		out = append(out, "A", "B", "B", "A")
	}
	return out
}

// RegionJitterStats summarizes device-span duration median, interquartile range
// (IQR = Q75 - Q25), and paired ABBA sign-test statistics for one named IKET
// region across arms A and B.
type RegionJitterStats struct {
	Region         string
	CountA         int
	CountB         int
	MedianANs      float64
	IQRANs         float64
	MedianBNs      float64
	IQRBNs         float64
	MedianDeltaNs  float64
	IQRRatio       float64
	SignWinsA      int
	SignWinsB      int
	SignTies       int
	SignTestPValue float64
}

// ReplayJitterReport summarizes a counterbalanced ABBA replay jitter comparison.
type ReplayJitterReport struct {
	Pairs    int
	Schedule []string
	Regions  []RegionJitterStats
}

// CompareReplayJitterABBA validates that steps follows a counterbalanced ABBA
// schedule ("A", "B", "B", "A" repeated for each 4-step quartet) and computes
// per-region device-span median, interquartile range (IQR = Q75 - Q25), and a
// two-sided exact binomial sign test across paired (A, B) trials.
func CompareReplayJitterABBA(steps []ABBAStep) (*ReplayJitterReport, error) {
	if len(steps) < 4 || len(steps)%4 != 0 {
		return nil, fmt.Errorf("cudagraph: ABBA schedule requires a positive multiple of 4 steps, got %d", len(steps))
	}

	wantQuartet := [4]string{"A", "B", "B", "A"}
	sched := make([]string, len(steps))
	for i, st := range steps {
		wantArm := wantQuartet[i%4]
		if st.Arm != wantArm {
			return nil, fmt.Errorf("cudagraph: step %d has arm %q, want %q for counterbalanced ABBA order", i, st.Arm, wantArm)
		}
		if st.Trace == nil {
			return nil, fmt.Errorf("cudagraph: step %d has nil IKET trace", i)
		}
		if err := st.Trace.Validate(); err != nil {
			return nil, fmt.Errorf("cudagraph: step %d invalid trace: %w", i, err)
		}
		sched[i] = st.Arm
	}

	// Collect per-step region durations and overall pooled durations for A and B.
	stepRegionDurs := make([]map[string][]float64, len(steps))
	regionSet := make(map[string]bool)
	pooledA := make(map[string][]float64)
	pooledB := make(map[string][]float64)

	for i, st := range steps {
		byRegion := extractRegionDurationsNs(st.Trace)
		stepRegionDurs[i] = byRegion
		for name, durs := range byRegion {
			regionSet[name] = true
			if st.Arm == "A" {
				pooledA[name] = append(pooledA[name], durs...)
			} else {
				pooledB[name] = append(pooledB[name], durs...)
			}
		}
	}
	if len(regionSet) == 0 {
		return nil, errors.New("cudagraph: no timed IKET ranges found across ABBA steps")
	}

	regions := make([]string, 0, len(regionSet))
	for name := range regionSet {
		regions = append(regions, name)
	}
	slices.Sort(regions)

	numQuartets := len(steps) / 4
	outRegions := make([]RegionJitterStats, 0, len(regions))
	for _, name := range regions {
		dursA := slices.Clone(pooledA[name])
		dursB := slices.Clone(pooledB[name])
		slices.Sort(dursA)
		slices.Sort(dursB)

		medA, iqrA := sortedMedianAndIQR(dursA)
		medB, iqrB := sortedMedianAndIQR(dursB)

		var iqrRatio float64
		if iqrB > 0 {
			iqrRatio = iqrA / iqrB
		}

		// Within each ABBA quartet [A0, B0, B1, A1], pair (A0, B0) and (A1, B1).
		var winsA, winsB, ties int
		comparePair := func(stepA, stepB int) {
			sa := stepRegionDurs[stepA][name]
			sb := stepRegionDurs[stepB][name]
			if len(sa) == 0 || len(sb) == 0 {
				return
			}
			cpa := slices.Clone(sa)
			cpb := slices.Clone(sb)
			slices.Sort(cpa)
			slices.Sort(cpb)
			ma, _ := sortedMedianAndIQR(cpa)
			mb, _ := sortedMedianAndIQR(cpb)
			switch cmp.Compare(ma, mb) {
			case -1:
				winsA++
			case 1:
				winsB++
			default:
				ties++
			}
		}
		for q := range numQuartets {
			base := 4 * q
			comparePair(base+0, base+1) // (A0, B0)
			comparePair(base+3, base+2) // (A1, B1)
		}

		outRegions = append(outRegions, RegionJitterStats{
			Region:         name,
			CountA:         len(dursA),
			CountB:         len(dursB),
			MedianANs:      medA,
			IQRANs:         iqrA,
			MedianBNs:      medB,
			IQRBNs:         iqrB,
			MedianDeltaNs:  medA - medB,
			IQRRatio:       iqrRatio,
			SignWinsA:      winsA,
			SignWinsB:      winsB,
			SignTies:       ties,
			SignTestPValue: twoSidedSignTestPValue(winsA, winsB),
		})
	}

	return &ReplayJitterReport{
		Pairs:    2 * numQuartets,
		Schedule: sched,
		Regions:  outRegions,
	}, nil
}

func extractRegionDurationsNs(it *iket.Trace) map[string][]float64 {
	out := make(map[string][]float64)
	collect := func(l iket.Launch) {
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

// sortedMedianAndIQR returns the median (Q50) and interquartile range
// (Q75 - Q25) of a pre-sorted slice using linear interpolation (Type 7
// quantile).
func sortedMedianAndIQR(sorted []float64) (median, iqr float64) {
	if len(sorted) == 0 {
		return 0, 0
	}
	median = sortedQuantile(sorted, 0.50)
	q25 := sortedQuantile(sorted, 0.25)
	q75 := sortedQuantile(sorted, 0.75)
	return median, q75 - q25
}

func sortedQuantile(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	pos := p * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

// twoSidedSignTestPValue returns the exact two-sided binomial sign-test p-value
// under H0: P(A < B) = 0.5 over n = winsA + winsB non-tied paired comparisons.
func twoSidedSignTestPValue(winsA, winsB int) float64 {
	n := winsA + winsB
	if n <= 0 {
		return 1.0
	}
	k := min(winsA, winsB)
	if 2*k == n {
		return 1.0
	}
	var tail float64
	for i := 0; i <= k; i++ {
		tail += math.Exp(logBinomCoeff(n, i) - float64(n)*math.Ln2)
	}
	p := 2.0 * tail
	if p > 1.0 {
		return 1.0
	}
	return p
}

func logBinomCoeff(n, k int) float64 {
	if k < 0 || k > n {
		return math.Inf(-1)
	}
	if k == 0 || k == n {
		return 0
	}
	lgN, _ := math.Lgamma(float64(n + 1))
	lgK, _ := math.Lgamma(float64(k + 1))
	lgNK, _ := math.Lgamma(float64(n - k + 1))
	return lgN - lgK - lgNK
}
