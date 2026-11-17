package timing

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
)

// RegionTrial records the observed region durations (in nanoseconds) for one
// step of a counterbalanced ABBA trial schedule.
type RegionTrial struct {
	Trial   int
	Arm     string
	Regions map[string][]float64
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
// (IQR = Q75 - Q25), and paired ABBA sign-test statistics for one named region
// across arms A and B.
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

// CompareRegionJitterABBA validates that trials follow a counterbalanced ABBA
// schedule ("A", "B", "B", "A" repeated for each 4-step quartet) and computes
// per-region duration median, interquartile range (IQR = Q75 - Q25), and a
// two-sided exact binomial sign test across paired (A, B) trials.
func CompareRegionJitterABBA(trials []RegionTrial) (*ReplayJitterReport, error) {
	if len(trials) < 4 || len(trials)%4 != 0 {
		return nil, fmt.Errorf("pairedtiming: ABBA schedule requires a positive multiple of 4 steps, got %d", len(trials))
	}

	wantQuartet := [4]string{"A", "B", "B", "A"}
	sched := make([]string, len(trials))
	regionSet := make(map[string]bool)
	pooledA := make(map[string][]float64)
	pooledB := make(map[string][]float64)

	for i, tr := range trials {
		wantArm := wantQuartet[i%4]
		if tr.Arm != wantArm {
			return nil, fmt.Errorf("pairedtiming: step %d has arm %q, want %q for counterbalanced ABBA order", i, tr.Arm, wantArm)
		}
		sched[i] = tr.Arm
		for name, durs := range tr.Regions {
			if len(durs) == 0 {
				continue
			}
			regionSet[name] = true
			if tr.Arm == "A" {
				pooledA[name] = append(pooledA[name], durs...)
			} else {
				pooledB[name] = append(pooledB[name], durs...)
			}
		}
	}
	if len(regionSet) == 0 {
		return nil, errors.New("pairedtiming: no timed regions found across ABBA steps")
	}

	regions := make([]string, 0, len(regionSet))
	for name := range regionSet {
		regions = append(regions, name)
	}
	slices.Sort(regions)

	numQuartets := len(trials) / 4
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

		var winsA, winsB, ties int
		comparePair := func(stepA, stepB int) {
			sa := trials[stepA].Regions[name]
			sb := trials[stepB].Regions[name]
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
			comparePair(base+0, base+1)
			comparePair(base+3, base+2)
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
			SignTestPValue: SignTest(winsA, winsB),
		})
	}

	return &ReplayJitterReport{
		Pairs:    2 * numQuartets,
		Schedule: sched,
		Regions:  outRegions,
	}, nil
}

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
