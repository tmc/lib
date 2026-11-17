package policysearch

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

// outcome converts simulator metrics to a goodput outcome. Latencies round
// up to the nanosecond, so a p99 over its target stays over it.
func outcome(m pdsim.SimMetrics) timing.GoodputOutcome {
	return timing.GoodputOutcome{
		Requests: m.NumRequests,
		TTFTP99:  timing.Millis(m.TTFTP99MS),
		ITLP99:   timing.Millis(m.ITLP99MS),
	}
}

// A Cell is one workload point. If Concurrency is positive the cell runs
// closed loop at that concurrency; otherwise it runs open loop at the
// requests' arrival times, with at most Cap requests in flight if Cap is
// positive.
type Cell struct {
	Name        string
	Requests    []pdsim.RequestSpec
	Concurrency int
	Cap         int
	// Load is the request mix of a rate cell; see RateEvaluator.
	Load *Load
}

// A Candidate is one point of the policy space. Name is its θ encoding.
type Candidate struct {
	Name   string
	Policy pdsim.Policy
	// Router routes requests among mixed GPUs; nil pools them.
	Router pdsim.Router
	// MaxStepRows, if positive, replaces the cost model's cap on rows
	// per step for this candidate.
	MaxStepRows int
	// Planner, if set, replaces the simulator's step planner for this
	// candidate; BurstCoalesce, if positive, its burst coalescing window.
	// Both apply to single-GPU unified steps only.
	Planner       *continuousbatch.StepPlanner
	BurstCoalesce time.Duration
}

// A Score is one candidate's result in one cell.
type Score struct {
	// Goodput is requests per second if the run met the SLO without
	// extrapolating, else 0.
	Goodput float64
	MetSLO  bool
	// Extrapolated reports that the run priced a step outside the cost
	// model's envelope. A search drifts toward whatever the model gets
	// wrong, so such a run scores no goodput even when it met the SLO.
	Extrapolated bool
	Metrics      pdsim.SimMetrics
	// Ladder is a rate cell's goodput search, and ExtrapolatedRuns its
	// runs scored as misses for leaving the envelope; see RateEvaluator.
	Ladder           *timing.GoodputResult
	ExtrapolatedRuns int
}

// An Evaluator scores a candidate in a cell.
type Evaluator interface {
	Evaluate(c Candidate, cell Cell) (Score, error)
}

// Simulator is an Evaluator that runs pdsim.
type Simulator struct {
	Config pdsim.SimConfig
	SLO    timing.SLO
}

// Evaluate runs c in cell and scores it against s.SLO.
func (s *Simulator) Evaluate(c Candidate, cell Cell) (Score, error) {
	if err := s.SLO.Validate(); err != nil {
		return Score{}, err
	}
	if c.Policy == nil {
		return Score{}, fmt.Errorf("candidate %q: no policy", c.Name)
	}
	if len(cell.Requests) == 0 {
		return Score{}, fmt.Errorf("cell %q: no requests", cell.Name)
	}
	cfg := s.Config
	cfg.Router = c.Router
	// Per-GPU clocks apply to routed static all-mixed candidates; the
	// others run lockstep.
	_, static := c.Policy.(*pdsim.StaticPolicy)
	cfg.PerGPUClocks = s.Config.PerGPUClocks && c.Router != nil && static
	if c.Planner != nil {
		cfg.Planner = c.Planner
	}
	if c.BurstCoalesce > 0 {
		cfg.BurstCoalesce = c.BurstCoalesce
	}
	if c.MaxStepRows > 0 {
		if cfg.Model == nil {
			cfg.Model = pdsim.DefaultL4Llama1BCostModel()
		}
		cfg.Model = cfg.Model.Clone()
		cfg.Model.MaxStepRows = c.MaxStepRows
	}
	var m pdsim.SimMetrics
	if cell.Concurrency > 0 {
		m = pdsim.RunClosedLoop(cfg, c.Policy, cell.Requests, cell.Concurrency)
	} else {
		m = pdsim.RunCappedOpenLoop(cfg, c.Policy, cell.Requests, cell.Cap)
	}
	if m.Error != "" {
		return Score{}, fmt.Errorf("candidate %q in %q: %s", c.Name, cell.Name, m.Error)
	}
	sc := Score{MetSLO: s.SLO.Met(outcome(m)), Extrapolated: m.ExtrapolatedSteps > 0, Metrics: m}
	if sc.MetSLO && !sc.Extrapolated {
		sc.Goodput = m.ReqPerSec
	}
	return sc, nil
}

// Result is a search's score matrix and its extracted choice.
type Result struct {
	Candidates []Candidate
	Cells      []Cell
	// Scores[i][j] is candidate i in cell j.
	Scores [][]Score
	// CellBest[j] is the index of the best candidate in cell j.
	CellBest []int
	// Regret[i] is candidate i's largest relative shortfall against
	// the cell best, over all cells: max_j (best_j - goodput_ij) / best_j.
	// A cell no candidate meets the SLO in contributes zero.
	Regret []float64
	// Best is the extracted choice: the smallest Regret, then the largest
	// total goodput, then the lowest index.
	Best int
}

// Search scores every candidate in every cell and extracts one deployment.
func Search(eval Evaluator, cands []Candidate, cells []Cell) (*Result, error) {
	if len(cands) == 0 {
		return nil, errors.New("search: no candidates")
	}
	if len(cells) == 0 {
		return nil, errors.New("search: no cells")
	}
	scores := make([][]Score, len(cands))
	for i, c := range cands {
		scores[i] = make([]Score, len(cells))
		for j, cell := range cells {
			sc, err := eval.Evaluate(c, cell)
			if err != nil {
				return nil, fmt.Errorf("search: evaluate %s in %s: %w", c.Name, cell.Name, err)
			}
			scores[i][j] = sc
		}
	}
	return extract(cands, cells, scores), nil
}

// extract builds a Result from a scored matrix: the per-cell best, each
// candidate's regret, and the extracted choice.
func extract(cands []Candidate, cells []Cell, scores [][]Score) *Result {
	r := &Result{
		Candidates: cands,
		Cells:      cells,
		Scores:     scores,
		CellBest:   make([]int, len(cells)),
		Regret:     make([]float64, len(cands)),
	}
	for j := range cells {
		for i := range cands {
			if r.Scores[i][j].Goodput > r.Scores[r.CellBest[j]][j].Goodput {
				r.CellBest[j] = i
			}
		}
	}
	total := make([]float64, len(cands))
	for i := range cands {
		for j := range cells {
			g := r.Scores[i][j].Goodput
			total[i] += g
			if best := r.Scores[r.CellBest[j]][j].Goodput; best > 0 {
				r.Regret[i] = math.Max(r.Regret[i], (best-g)/best)
			}
		}
	}
	for i := range cands {
		b := r.Best
		if r.Regret[i] < r.Regret[b] || r.Regret[i] == r.Regret[b] && total[i] > total[b] {
			r.Best = i
		}
	}
	return r
}

// Table formats the goodput matrix under slo, one row per candidate,
// marking each cell's best with * and the extracted choice with >.
func (r *Result) Table(slo timing.SLO) string {
	var b strings.Builder
	fmt.Fprintf(&b, "goodput req/s at %v\n", slo)
	if r.envelopeOwed() {
		fmt.Fprintf(&b, "cost model envelope owed: no step was checked for extrapolation\n")
	}
	fmt.Fprintf(&b, "%-2s%-44s", "", "candidate")
	for _, c := range r.Cells {
		fmt.Fprintf(&b, " %10s", c.Name)
	}
	fmt.Fprintf(&b, " %7s\n", "regret")
	for i, c := range r.Candidates {
		mark := " "
		if i == r.Best {
			mark = ">"
		}
		fmt.Fprintf(&b, "%-2s%-44s", mark, c.Name)
		for j := range r.Cells {
			sc := r.Scores[i][j]
			s := "miss"
			switch {
			case sc.Extrapolated:
				s = "extrap"
			case sc.MetSLO:
				s = fmt.Sprintf("%.2f", sc.Goodput)
			}
			if r.CellBest[j] == i && sc.Goodput > 0 {
				s += "*"
			}
			fmt.Fprintf(&b, " %10s", s)
		}
		fmt.Fprintf(&b, " %6.1f%%\n", 100*r.Regret[i])
	}
	return b.String()
}

// envelopeOwed reports whether any score came from a cost model with no
// envelope.
func (r *Result) envelopeOwed() bool {
	for _, row := range r.Scores {
		for _, sc := range row {
			if sc.Metrics.EnvelopeOwed {
				return true
			}
		}
	}
	return false
}
