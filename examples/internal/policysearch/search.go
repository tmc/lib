package policysearch

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// SLO is the goodput target: a run counts only if both p99s meet their
// targets. The zero value is not usable; every search states its SLO.
type SLO struct {
	TTFTP99 time.Duration
	ITLP99  time.Duration
}

func (s SLO) String() string {
	return fmt.Sprintf("ttft_p99<=%gms itl_p99<=%gms",
		float64(s.TTFTP99)/float64(time.Millisecond), float64(s.ITLP99)/float64(time.Millisecond))
}

func (s SLO) validate() error {
	if s.TTFTP99 <= 0 || s.ITLP99 <= 0 {
		return fmt.Errorf("slo %v: both targets must be positive", s)
	}
	return nil
}

// Met reports whether m meets both p99 targets.
func (s SLO) Met(m pdsim.SimMetrics) bool {
	ms := func(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
	return m.TTFTP99MS <= ms(s.TTFTP99) && m.ITLP99MS <= ms(s.ITLP99)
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
}

// A Score is one candidate's result in one cell.
type Score struct {
	// Goodput is requests per second if the run met the SLO, else 0.
	Goodput float64
	MetSLO  bool
	Metrics pdsim.SimMetrics
}

// An Evaluator scores a candidate in a cell.
type Evaluator interface {
	Evaluate(c Candidate, cell Cell) (Score, error)
}

// Simulator is an Evaluator that runs pdsim.
type Simulator struct {
	Config pdsim.SimConfig
	SLO    SLO
}

// Evaluate runs c in cell and scores it against s.SLO.
func (s *Simulator) Evaluate(c Candidate, cell Cell) (Score, error) {
	if err := s.SLO.validate(); err != nil {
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
	sc := Score{MetSLO: s.SLO.Met(m), Metrics: m}
	if sc.MetSLO {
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
	r := &Result{
		Candidates: cands,
		Cells:      cells,
		Scores:     make([][]Score, len(cands)),
		CellBest:   make([]int, len(cells)),
		Regret:     make([]float64, len(cands)),
	}
	for i, c := range cands {
		r.Scores[i] = make([]Score, len(cells))
		for j, cell := range cells {
			sc, err := eval.Evaluate(c, cell)
			if err != nil {
				return nil, fmt.Errorf("search: evaluate %s in %s: %w", c.Name, cell.Name, err)
			}
			r.Scores[i][j] = sc
		}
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
	return r, nil
}

// Table formats the goodput matrix under slo, one row per candidate,
// marking each cell's best with * and the extracted choice with >.
func (r *Result) Table(slo SLO) string {
	var b strings.Builder
	fmt.Fprintf(&b, "goodput req/s at %v\n", slo)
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
			if sc.MetSLO {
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
