package paretobench

import (
	"cmp"
	"fmt"
	"slices"
)

// Projection identifies a 2D projection of the 3D (cost, TTFT p99, throughput)
// objective space.
type Projection string

const (
	// ProjCostVsTTFT minimizes cost ($/1M output tokens) and TTFT p99 (ms).
	ProjCostVsTTFT Projection = "cost_vs_ttft"
	// ProjCostVsThroughput minimizes cost ($/1M output tokens) and maximizes
	// output throughput (tok/s).
	ProjCostVsThroughput Projection = "cost_vs_throughput"
)

// SLO defines optional service-level objective thresholds. Zero fields leave
// the corresponding metric unconstrained.
type SLO struct {
	MaxTTFTP99MS     float64 `json:"max_ttft_p99_ms,omitempty"`
	MaxTPOTP99MS     float64 `json:"max_tpot_p99_ms,omitempty"`
	MinOutputTokPerS float64 `json:"min_output_tok_per_s,omitempty"`
}

// Validate reports whether all thresholds in s are finite and non-negative.
func (s *SLO) Validate() error {
	if s == nil {
		return nil
	}
	if !isFiniteNonNeg(s.MaxTTFTP99MS) {
		return fmt.Errorf("slo: max_ttft_p99_ms must be finite and non-negative, got %v", s.MaxTTFTP99MS)
	}
	if !isFiniteNonNeg(s.MaxTPOTP99MS) {
		return fmt.Errorf("slo: max_tpot_p99_ms must be finite and non-negative, got %v", s.MaxTPOTP99MS)
	}
	if !isFiniteNonNeg(s.MinOutputTokPerS) {
		return fmt.Errorf("slo: min_output_tok_per_s must be finite and non-negative, got %v", s.MinOutputTokPerS)
	}
	return nil
}

// Satisfied reports whether p meets every active threshold in s.
func (s *SLO) Satisfied(p Point) bool {
	if s == nil {
		return true
	}
	if s.MaxTTFTP99MS > 0 && p.TTFTP99MS > s.MaxTTFTP99MS {
		return false
	}
	if s.MaxTPOTP99MS > 0 && p.TPOTP99MS > s.MaxTPOTP99MS {
		return false
	}
	if s.MinOutputTokPerS > 0 && p.OutputTokPerS < s.MinOutputTokPerS {
		return false
	}
	return true
}

// Dominates reports whether a strictly 3D-Pareto-dominates b:
// lower-or-equal cost, lower-or-equal TTFT p99, higher-or-equal output
// throughput, with at least one strict improvement.
func Dominates(a, b Point) bool {
	if !isFinitePositive(a.CostPer1MTokUSD) || !isFinitePositive(b.CostPer1MTokUSD) {
		return false
	}
	if !isFinitePositive(a.TTFTP99MS) || !isFinitePositive(b.TTFTP99MS) {
		return false
	}
	if !isFinitePositive(a.OutputTokPerS) || !isFinitePositive(b.OutputTokPerS) {
		return false
	}
	noWorse := a.CostPer1MTokUSD <= b.CostPer1MTokUSD &&
		a.TTFTP99MS <= b.TTFTP99MS &&
		a.OutputTokPerS >= b.OutputTokPerS
	if !noWorse {
		return false
	}
	return a.CostPer1MTokUSD < b.CostPer1MTokUSD ||
		a.TTFTP99MS < b.TTFTP99MS ||
		a.OutputTokPerS > b.OutputTokPerS
}

// Dominates2D reports whether a strictly 2D-Pareto-dominates b in proj.
func Dominates2D(a, b Point, proj Projection) bool {
	if !isFinitePositive(a.CostPer1MTokUSD) || !isFinitePositive(b.CostPer1MTokUSD) {
		return false
	}
	switch proj {
	case ProjCostVsTTFT:
		if !isFinitePositive(a.TTFTP99MS) || !isFinitePositive(b.TTFTP99MS) {
			return false
		}
		return a.CostPer1MTokUSD <= b.CostPer1MTokUSD &&
			a.TTFTP99MS <= b.TTFTP99MS &&
			(a.CostPer1MTokUSD < b.CostPer1MTokUSD || a.TTFTP99MS < b.TTFTP99MS)
	case ProjCostVsThroughput:
		if !isFinitePositive(a.OutputTokPerS) || !isFinitePositive(b.OutputTokPerS) {
			return false
		}
		return a.CostPer1MTokUSD <= b.CostPer1MTokUSD &&
			a.OutputTokPerS >= b.OutputTokPerS &&
			(a.CostPer1MTokUSD < b.CostPer1MTokUSD || a.OutputTokPerS > b.OutputTokPerS)
	default:
		return false
	}
}

// Analysis holds validated points, rejected points, SLO-feasible points, exact
// 3D and 2D Pareto frontiers, and 3D dominance links.
//
// DominatedBy maps each dominated index in SLOFeasible to the sorted indices in
// SLOFeasible that 3D-dominate it.
type Analysis struct {
	ValidPoints              []Point       `json:"valid_points"`
	RejectedPoints           []Point       `json:"rejected_points,omitempty"`
	SLOFeasible              []Point       `json:"slo_feasible"`
	Frontier3D               []Point       `json:"frontier_3d"`
	FrontierCostVsTTFT       []Point       `json:"frontier_cost_vs_ttft"`
	FrontierCostVsThroughput []Point       `json:"frontier_cost_vs_throughput"`
	DominatedBy              map[int][]int `json:"dominated_by,omitempty"`
}

// Analyze partitions points into ValidPoints and RejectedPoints, filters valid
// points by slo (if non-nil), and computes the exact 3D and 2D Pareto
// frontiers over SLOFeasible. Invalid, contended, non-finite, or non-positive
// points are always placed in RejectedPoints and never appear on any frontier.
func Analyze(points []Point, slo *SLO) (Analysis, error) {
	if err := slo.Validate(); err != nil {
		return Analysis{}, err
	}

	out := Analysis{
		ValidPoints:              make([]Point, 0, len(points)),
		SLOFeasible:              make([]Point, 0, len(points)),
		Frontier3D:               make([]Point, 0),
		FrontierCostVsTTFT:       make([]Point, 0),
		FrontierCostVsThroughput: make([]Point, 0),
		DominatedBy:              make(map[int][]int),
	}

	for _, p := range points {
		if ok, reason := checkPointUsable(p); !ok {
			p.Valid = false
			if p.InvalidReason == "" {
				p.InvalidReason = reason
			}
			out.RejectedPoints = append(out.RejectedPoints, p)
			continue
		}
		out.ValidPoints = append(out.ValidPoints, p)
		if slo.Satisfied(p) {
			out.SLOFeasible = append(out.SLOFeasible, p)
		}
	}

	n := len(out.SLOFeasible)
	for i := 0; i < n; i++ {
		var doms []int
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			if Dominates(out.SLOFeasible[j], out.SLOFeasible[i]) {
				doms = append(doms, j)
			}
		}
		if len(doms) > 0 {
			out.DominatedBy[i] = doms
		} else {
			out.Frontier3D = append(out.Frontier3D, out.SLOFeasible[i])
		}
	}

	for i := 0; i < n; i++ {
		domTTFT := false
		domThru := false
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			if !domTTFT && Dominates2D(out.SLOFeasible[j], out.SLOFeasible[i], ProjCostVsTTFT) {
				domTTFT = true
			}
			if !domThru && Dominates2D(out.SLOFeasible[j], out.SLOFeasible[i], ProjCostVsThroughput) {
				domThru = true
			}
			if domTTFT && domThru {
				break
			}
		}
		if !domTTFT {
			out.FrontierCostVsTTFT = append(out.FrontierCostVsTTFT, out.SLOFeasible[i])
		}
		if !domThru {
			out.FrontierCostVsThroughput = append(out.FrontierCostVsThroughput, out.SLOFeasible[i])
		}
	}

	slices.SortFunc(out.Frontier3D, func(a, b Point) int {
		return cmp.Or(
			cmp.Compare(a.CostPer1MTokUSD, b.CostPer1MTokUSD),
			cmp.Compare(a.TTFTP99MS, b.TTFTP99MS),
			cmp.Compare(b.OutputTokPerS, a.OutputTokPerS),
			cmp.Compare(a.Engine, b.Engine),
			cmp.Compare(a.Concurrency, b.Concurrency),
		)
	})
	slices.SortFunc(out.FrontierCostVsTTFT, func(a, b Point) int {
		return cmp.Or(
			cmp.Compare(a.TTFTP99MS, b.TTFTP99MS),
			cmp.Compare(a.CostPer1MTokUSD, b.CostPer1MTokUSD),
			cmp.Compare(a.Engine, b.Engine),
			cmp.Compare(a.Concurrency, b.Concurrency),
		)
	})
	slices.SortFunc(out.FrontierCostVsThroughput, func(a, b Point) int {
		return cmp.Or(
			cmp.Compare(a.OutputTokPerS, b.OutputTokPerS),
			cmp.Compare(a.CostPer1MTokUSD, b.CostPer1MTokUSD),
			cmp.Compare(a.Engine, b.Engine),
			cmp.Compare(a.Concurrency, b.Concurrency),
		)
	})

	return out, nil
}

func checkPointUsable(p Point) (bool, string) {
	if p.Contended {
		return false, "contended GPU/host measurement"
	}
	if !p.Valid {
		if p.InvalidReason != "" {
			return false, p.InvalidReason
		}
		return false, "point marked invalid"
	}
	if !isFinitePositive(p.CostPer1MTokUSD) {
		return false, fmt.Sprintf("invalid cost_per_1m_tok_usd %v", p.CostPer1MTokUSD)
	}
	if !isFinitePositive(p.TTFTP99MS) {
		return false, fmt.Sprintf("invalid ttft_p99_ms %v", p.TTFTP99MS)
	}
	if !isFinitePositive(p.OutputTokPerS) {
		return false, fmt.Sprintf("invalid output_tok_per_s %v", p.OutputTokPerS)
	}
	if !isFiniteNonNeg(p.TTFTP50MS) {
		return false, fmt.Sprintf("invalid ttft_p50_ms %v", p.TTFTP50MS)
	}
	if !isFiniteNonNeg(p.TPOTP99MS) {
		return false, fmt.Sprintf("invalid tpot_p99_ms %v", p.TPOTP99MS)
	}
	if !isFiniteNonNeg(p.GoodputReqPerS) {
		return false, fmt.Sprintf("invalid goodput_req_per_s %v", p.GoodputReqPerS)
	}
	return true, ""
}
