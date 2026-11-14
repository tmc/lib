package policysearch

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdsim"
)

// A Structure is one point of the outer level: a restart-only choice, such
// as unified mixed steps, a green-context split or a node's role split.
// Inner lists the live-policy candidates that structure admits; Inner[0]
// is its default, the candidate run when the inner level is disabled.
type Structure struct {
	Name  string
	Inner []Candidate
}

// TwoLevelResult is a two-level search's per-structure inner searches and
// the outer extraction over their choices.
type TwoLevelResult struct {
	Structures []Structure
	// Inner[k] is the inner search over Structures[k].Inner.
	Inner []*Result
	// Outer ranks each structure's inner choice; Outer.Candidates[k] is
	// Structures[k]'s, and Outer.Best indexes Structures.
	Outer *Result
	// Evaluations counts simulator runs.
	Evaluations int
}

// Best returns the extracted deployment.
func (r *TwoLevelResult) Best() Candidate { return r.Outer.Candidates[r.Outer.Best] }

// TwoLevelSearch searches each structure's inner candidates for the one
// with the least regret against that structure's own per-cell best, then
// extracts one structure by least regret among those choices.
func TwoLevelSearch(eval Evaluator, structs []Structure, cells []Cell) (*TwoLevelResult, error) {
	if len(structs) == 0 {
		return nil, errors.New("two-level search: no structures")
	}
	r := &TwoLevelResult{Structures: structs, Inner: make([]*Result, len(structs))}
	chosen := make([]Candidate, len(structs))
	scores := make([][]Score, len(structs))
	for k, s := range structs {
		in, err := Search(eval, s.Inner, cells)
		if err != nil {
			return nil, fmt.Errorf("two-level search: structure %s: %w", s.Name, err)
		}
		r.Inner[k] = in
		r.Evaluations += len(s.Inner) * len(cells)
		chosen[k] = in.Candidates[in.Best]
		scores[k] = in.Scores[in.Best]
	}
	r.Outer = extract(chosen, cells, scores)
	return r, nil
}

// OuterOnly returns each structure's default inner candidate: the space a
// search covers when the inner level is disabled. A structure with no
// inner candidates contributes none.
func OuterOnly(structs []Structure) []Candidate {
	cands := make([]Candidate, 0, len(structs))
	for _, s := range structs {
		if len(s.Inner) > 0 {
			cands = append(cands, s.Inner[0])
		}
	}
	return cands
}

// Flat returns every structure's inner candidates as one list.
func Flat(structs []Structure) []Candidate {
	var cands []Candidate
	for _, s := range structs {
		cands = append(cands, s.Inner...)
	}
	return cands
}

// structCandidate names an inner candidate "<structure> | <theta>".
func structCandidate(structure, theta string, c Candidate) Candidate {
	c.Name = structure + " | " + theta
	return c
}

// GPUCoalesce are the burst coalescing windows the single-GPU inner level
// searches for unified mixed steps.
var GPUCoalesce = []time.Duration{0, 20 * time.Millisecond}

// GPUPlannerTargets are the step planner's ITL targets the single-GPU inner
// level searches, as fractions of the ITL SLO.
var GPUPlannerTargets = []float64{0.5, 0.7, 0.9}

// GPUWaveRows are the prefill wave sizes, in rows, the inner level
// searches for a green-context split.
var GPUWaveRows = []int{128, 256, 512}

// GPUStructures returns the single-GPU two-level space for m at an ITL SLO
// of itlSLO. The outer level is unified mixed steps or a green split at
// each valid decode SM count. Mixed's inner level is a static chunk or the
// step planner at each target in GPUPlannerTargets, each with and without
// burst coalescing; its default is chunk=MaxStepRows without coalescing,
// the cost model's own cap. A green split's inner level is its prefill
// wave size, defaulting to MaxStepRows.
func GPUStructures(m *pdsim.CostModel, itlSLO time.Duration) ([]Structure, error) {
	if itlSLO <= 0 {
		return nil, errors.New("gpu structures: itl slo must be positive")
	}
	chunks := []int{m.MaxStepRows}
	for _, ch := range GPUChunks {
		if ch < m.MaxStepRows {
			chunks = append(chunks, ch)
		}
	}
	mixed := Structure{Name: "mixed"}
	for _, co := range GPUCoalesce {
		suffix := ""
		if co > 0 {
			suffix = fmt.Sprintf(" coalesce=%v", co)
		}
		for _, ch := range chunks {
			c, err := GPUTheta{Chunk: ch}.Candidate(m)
			if err != nil {
				return nil, fmt.Errorf("gpu structures: %w", err)
			}
			c.BurstCoalesce = co
			mixed.Inner = append(mixed.Inner, structCandidate("mixed", fmt.Sprintf("chunk=%d%s", ch, suffix), c))
		}
		for _, f := range GPUPlannerTargets {
			target := f * float64(itlSLO) / float64(time.Millisecond)
			p, err := continuousbatch.NewStepPlanner(m, target, chunks[1:], chunks[1])
			if err != nil {
				return nil, fmt.Errorf("gpu structures: planner at %.2fms: %w", target, err)
			}
			c := Candidate{Policy: pdsim.NewStaticMixedPolicy(), Planner: p, BurstCoalesce: co}
			mixed.Inner = append(mixed.Inner, structCandidate("mixed", fmt.Sprintf("planner itl<=%.3gms%s", target, suffix), c))
		}
	}
	structs := []Structure{mixed}
	for d := m.AlignSMs(0); d <= m.AlignSMs(m.TotalSMs); d += max(1, m.SMGranularity) {
		th := GPUTheta{Green: true, DecodeSMs: d}
		s := Structure{Name: th.String()}
		rows := []int{m.MaxStepRows}
		for _, w := range GPUWaveRows {
			if w < m.MaxStepRows {
				rows = append(rows, w)
			}
		}
		for _, w := range rows {
			c, err := th.Candidate(m)
			if err != nil {
				return nil, fmt.Errorf("gpu structures: %w", err)
			}
			if w != m.MaxStepRows {
				c.MaxStepRows = w
			}
			s.Inner = append(s.Inner, structCandidate(s.Name, fmt.Sprintf("wave=%d", w), c))
		}
		structs = append(structs, s)
	}
	return structs, nil
}

// NodeStepRows are the per-GPU step row caps the node inner level searches.
var NodeStepRows = []int{128, 256, 384}

// NodeStructures returns the two-level space on numGPUs GPUs with cost
// model m. The outer level is each static role split and router from
// NodeCandidates, and dynamic role switching routed least-loaded. Every
// structure's inner level is its step row cap from NodeStepRows; dynamic
// switching also searches its split and merge queue depths. Defaults are
// m.MaxStepRows rows and, for dynamic switching, split>=4 merge<=0.
func NodeStructures(m *pdsim.CostModel, numGPUs int) ([]Structure, error) {
	all, err := NodeCandidates(numGPUs)
	if err != nil {
		return nil, fmt.Errorf("node structures: %w", err)
	}
	rows := []int{m.MaxStepRows}
	for _, r := range NodeStepRows {
		if r < m.MaxStepRows {
			rows = append(rows, r)
		}
	}
	withRows := func(structure, theta string, c Candidate) []Candidate {
		var out []Candidate
		for _, r := range rows {
			c := c
			if r != m.MaxStepRows {
				c.MaxStepRows = r
			}
			out = append(out, structCandidate(structure, strings.TrimSpace(fmt.Sprintf("%s rows=%d", theta, r)), c))
		}
		return out
	}
	var structs []Structure
	dyn := Structure{Name: "dynamic router=least-loaded"}
	for _, c := range all {
		th, err := ParseNodeTheta(c.Name)
		if err != nil {
			return nil, fmt.Errorf("node structures: %w", err)
		}
		if !th.Dynamic {
			structs = append(structs, Structure{Name: c.Name, Inner: withRows(c.Name, "", c)})
			continue
		}
		inner := withRows(dyn.Name, fmt.Sprintf("split>=%d merge<=%d", th.Split, th.Merge), c)
		if th.Split == 4 && th.Merge == 0 {
			dyn.Inner = append(inner, dyn.Inner...)
		} else {
			dyn.Inner = append(dyn.Inner, inner...)
		}
	}
	if len(dyn.Inner) > 0 {
		structs = append(structs, dyn)
	}
	return structs, nil
}
