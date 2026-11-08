package cudacmp

import (
	"cmp"
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// IKETRegionDiff compares the latency distribution of one named IKET region
// between a baseline and a candidate trace.
type IKETRegionDiff struct {
	Name             string  `json:"name"`
	BaselineCount    int     `json:"baseline_count"`
	CandidateCount   int     `json:"candidate_count"`
	BaselineTotalNs  uint64  `json:"baseline_total_ns"`
	CandidateTotalNs uint64  `json:"candidate_total_ns"`
	BaselineMeanNs   float64 `json:"baseline_mean_ns"`
	CandidateMeanNs  float64 `json:"candidate_mean_ns"`
	BaselineP99Ns    uint64  `json:"baseline_p99_ns"`
	CandidateP99Ns   uint64  `json:"candidate_p99_ns"`
	DeltaTotalNs     int64   `json:"delta_total_ns"`
	Speedup          float64 `json:"speedup"`
	Regressed        bool    `json:"regressed"`
}

// IKETEdgeDiff compares one compile-time [iket.DAG] dependency edge
// across a baseline and a candidate IKET trace.
type IKETEdgeDiff struct {
	Source              string `json:"source"`
	Target              string `json:"target"`
	Tensor              string `json:"tensor,omitempty"`
	SyncKind            string `json:"sync_kind,omitempty"`
	BaselinePairs       int    `json:"baseline_pairs"`
	CandidatePairs      int    `json:"candidate_pairs"`
	BaselineViolations  int    `json:"baseline_violations"`
	CandidateViolations int    `json:"candidate_violations"`
	BaselineMinGapNs    int64  `json:"baseline_min_gap_ns"`
	CandidateMinGapNs   int64  `json:"candidate_min_gap_ns"`
	BaselineMaxGapNs    int64  `json:"baseline_max_gap_ns"`
	CandidateMaxGapNs   int64  `json:"candidate_max_gap_ns"`
	DeltaMinGapNs       int64  `json:"delta_min_gap_ns"`
	NewViolations       bool   `json:"new_violations"`
}

// IKETComparison holds the differential sub-kernel region and DAG-edge
// analysis between a baseline and a candidate [iket.Trace].
type IKETComparison struct {
	Kernel              string           `json:"kernel"`
	BaselineTotalNs     uint64           `json:"baseline_total_ns"`
	CandidateTotalNs    uint64           `json:"candidate_total_ns"`
	DeltaTotalNs        int64            `json:"delta_total_ns"`
	OverallSpeedup      float64          `json:"overall_speedup"`
	Regions             []IKETRegionDiff `json:"regions"`
	Edges               []IKETEdgeDiff   `json:"edges,omitempty"`
	BaselineViolations  int              `json:"baseline_violations"`
	CandidateViolations int              `json:"candidate_violations"`
	Validity            any              `json:"validity,omitempty"`
}

// CompareIKET computes a region-by-region and optional DAG-edge differential
// comparison between baseline and candidate IKET traces.
func CompareIKET(baseline, candidate *iket.Trace, dag *iket.DAG) (*IKETComparison, error) {
	if baseline == nil {
		return nil, errors.New("cudacmp: nil baseline IKET trace")
	}
	if err := baseline.Validate(); err != nil {
		return nil, fmt.Errorf("cudacmp: baseline trace: %w", err)
	}
	if candidate == nil {
		return nil, errors.New("cudacmp: nil candidate IKET trace")
	}
	if err := candidate.Validate(); err != nil {
		return nil, fmt.Errorf("cudacmp: candidate trace: %w", err)
	}

	baseSums, err := baseline.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudacmp: summarize baseline regions: %w", err)
	}
	candSums, err := candidate.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudacmp: summarize candidate regions: %w", err)
	}

	baseByName := make(map[string]iket.RegionSummary, len(baseSums))
	nameSet := make(map[string]struct{}, len(baseSums)+len(candSums))
	for _, s := range baseSums {
		baseByName[s.Name] = s
		nameSet[s.Name] = struct{}{}
	}
	candByName := make(map[string]iket.RegionSummary, len(candSums))
	for _, s := range candSums {
		candByName[s.Name] = s
		nameSet[s.Name] = struct{}{}
	}

	baseP99 := regionP99ByName(baseline)
	candP99 := regionP99ByName(candidate)

	names := make([]string, 0, len(nameSet))
	for name := range nameSet {
		names = append(names, name)
	}
	slices.SortFunc(names, cmp.Compare[string])

	comp := &IKETComparison{
		Kernel:  firstIKETKernelName(baseline, candidate),
		Regions: make([]IKETRegionDiff, 0, len(names)),
	}

	for _, name := range names {
		bs := baseByName[name]
		cs := candByName[name]

		bCount := bs.Ranges
		if bCount == 0 {
			bCount = bs.Markers
		}
		cCount := cs.Ranges
		if cCount == 0 {
			cCount = cs.Markers
		}

		var bMean, cMean float64
		if bs.Ranges > 0 {
			bMean = float64(bs.TotalDurNs) / float64(bs.Ranges)
		}
		if cs.Ranges > 0 {
			cMean = float64(cs.TotalDurNs) / float64(cs.Ranges)
		}

		delta := int64(cs.TotalDurNs) - int64(bs.TotalDurNs)
		var speedup float64
		if cs.TotalDurNs > 0 && bs.TotalDurNs > 0 {
			speedup = float64(bs.TotalDurNs) / float64(cs.TotalDurNs)
		}
		regressed := bCount > 0 && cCount > 0 && cs.TotalDurNs > bs.TotalDurNs

		comp.Regions = append(comp.Regions, IKETRegionDiff{
			Name:             name,
			BaselineCount:    bCount,
			CandidateCount:   cCount,
			BaselineTotalNs:  bs.TotalDurNs,
			CandidateTotalNs: cs.TotalDurNs,
			BaselineMeanNs:   bMean,
			CandidateMeanNs:  cMean,
			BaselineP99Ns:    baseP99[name],
			CandidateP99Ns:   candP99[name],
			DeltaTotalNs:     delta,
			Speedup:          speedup,
			Regressed:        regressed,
		})

		comp.BaselineTotalNs += bs.TotalDurNs
		comp.CandidateTotalNs += cs.TotalDurNs
	}

	comp.DeltaTotalNs = int64(comp.CandidateTotalNs) - int64(comp.BaselineTotalNs)
	if comp.CandidateTotalNs > 0 && comp.BaselineTotalNs > 0 {
		comp.OverallSpeedup = float64(comp.BaselineTotalNs) / float64(comp.CandidateTotalNs)
	}

	if dag != nil {
		baseEdges, baseViols, err := dag.CheckTrace(baseline)
		if err != nil {
			return nil, fmt.Errorf("cudacmp: check baseline DAG: %w", err)
		}
		candEdges, candViols, err := dag.CheckTrace(candidate)
		if err != nil {
			return nil, fmt.Errorf("cudacmp: check candidate DAG: %w", err)
		}
		comp.BaselineViolations = len(baseViols)
		comp.CandidateViolations = len(candViols)
		comp.Edges = make([]IKETEdgeDiff, len(baseEdges))
		for i := range baseEdges {
			be := baseEdges[i]
			ce := candEdges[i]
			comp.Edges[i] = IKETEdgeDiff{
				Source:              be.Source,
				Target:              be.Target,
				Tensor:              be.Label,
				SyncKind:            be.Via,
				BaselinePairs:       be.Count,
				CandidatePairs:      ce.Count,
				BaselineViolations:  be.Violations,
				CandidateViolations: ce.Violations,
				BaselineMinGapNs:    be.MinGapNs,
				CandidateMinGapNs:   ce.MinGapNs,
				BaselineMaxGapNs:    be.MaxGapNs,
				CandidateMaxGapNs:   ce.MaxGapNs,
				DeltaMinGapNs:       ce.MinGapNs - be.MinGapNs,
				NewViolations:       ce.Violations > be.Violations,
			}
		}
	}

	return comp, nil
}

func firstIKETKernelName(traces ...*iket.Trace) string {
	for _, it := range traces {
		if it == nil {
			continue
		}
		for _, l := range it.Launches {
			if l.KernelName != "" {
				return l.KernelName
			}
		}
		for _, gls := range it.GraphLaunches {
			for _, l := range gls {
				if l.KernelName != "" {
					return l.KernelName
				}
			}
		}
	}
	return ""
}

func regionP99ByName(it *iket.Trace) map[string]uint64 {
	byName := make(map[string][]uint64)
	collect := func(l iket.Launch) {
		for _, r := range l.Ranges {
			name := it.StringTable[r.RangeNameIdx]
			byName[name] = append(byName[name], r.EndTs-r.StartTs)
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
	out := make(map[string]uint64, len(byName))
	for name, durs := range byName {
		if len(durs) == 0 {
			continue
		}
		slices.Sort(durs)
		idx := (len(durs) * 99) / 100
		if idx >= len(durs) {
			idx = len(durs) - 1
		}
		out[name] = durs[idx]
	}
	return out
}
