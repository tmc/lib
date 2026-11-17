// Command twolevel runs the two-level policy search ablation on the
// calibrated simulator.
//
// For each scope (one GPU, a node of two) and each workload regime it
// runs five searches: the hand grid, the outer level alone (every
// structure at its default live policy), the inner level alone (the
// default structure, every live policy), the two-level search, and a flat
// search over the two-level space. Each extracted deployment is then
// scored on held-out arrivals against the hand grid's per-cell best.
//
// Usage:
//
//	twolevel [-itl 15ms] [-ttft 1s] [-requests 200] [-json out.json]
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/examples/internal/policysearch"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

var (
	itl      = flag.Duration("itl", 15*time.Millisecond, "ITL p99 target")
	ttft     = flag.Duration("ttft", time.Second, "TTFT p99 target")
	requests = flag.Int("requests", 200, "requests per ladder run")
	heldOut  = flag.Uint64("heldout-seed", 100, "seed offset of the held-out arrivals")
	jsonOut  = flag.String("json", "", "write the results as JSON to this file")
)

// A regime is a workload mix searched as its own deployment.
type regime struct {
	name string
	load policysearch.Load
}

var regimes = []regime{
	{"chat", policysearch.Load{Prompt: pdsim.UniformDist(128, 512), Output: pdsim.UniformDist(64, 256)}},
	{"long_prompt", policysearch.Load{Prompt: pdsim.UniformDist(1024, 2048), Output: pdsim.UniformDist(32, 128)}},
	{"long_output", policysearch.Load{Prompt: pdsim.UniformDist(64, 256), Output: pdsim.UniformDist(512, 1024)}},
	{"servebench_var", policysearch.Load{Prompt: pdsim.UniformDist(200, 400), Output: pdsim.UniformDist(32, 256)}},
}

var caps = []int{16, 64}

// An arm is one search's extracted deployment.
type arm struct {
	Name        string    `json:"arm"`
	Extracted   string    `json:"extracted"`
	Evaluations int       `json:"evaluations"`
	Search      []float64 `json:"search_goodput"`
	HeldOut     []float64 `json:"heldout_goodput"`
	// WorstRatio is min over cells with a positive bar of held-out
	// goodput over the held-out hand bar, or -1 if no cell has one.
	WorstRatio float64 `json:"worst_ratio"`
	Total      float64 `json:"heldout_total"`
}

type row struct {
	Scope   string    `json:"scope"`
	Regime  string    `json:"regime"`
	Cells   []string  `json:"cells"`
	Bar     []float64 `json:"heldout_hand_bar"`
	BarArm  []string  `json:"heldout_hand_bar_candidate"`
	Arms    []arm     `json:"arms"`
	Elapsed string    `json:"elapsed"`
}

type scope struct {
	name    string
	cfg     pdsim.SimConfig
	hand    []policysearch.Candidate
	structs []policysearch.Structure
	// def is the default structure, the one the inner-only arm searches.
	def string
	// control is a deliberately bad structure; inner-only at it is the
	// positive control for the outer level's gain.
	control string
}

func main() {
	log.SetFlags(0)
	flag.Parse()
	slo := timing.SLO{TTFTP99: *ttft, ITLP99: *itl}
	m := pdsim.DefaultL4Llama1BCostModel()

	gpuHand, err := policysearch.HandGrid(m)
	check(err)
	gpuStructs, err := policysearch.GPUStructures(m, *itl)
	check(err)
	nodeHand, err := policysearch.NodeCandidates(2)
	check(err)
	nodeStructs, err := policysearch.NodeStructures(m, 2)
	check(err)
	pinned, err := policysearch.NodeTheta{Mixed: 2, Router: "pinned(0)"}.Candidate(2)
	check(err)
	nodeStructs = append(nodeStructs, policysearch.Structure{Name: pinned.Name, Inner: []policysearch.Candidate{pinned}})
	scopes := []scope{
		{name: "gpu1", cfg: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), hand: gpuHand, structs: gpuStructs, def: "mixed"},
		{name: "node2", cfg: pdsim.DefaultSimConfig(m, pdsim.LevelNode, 2), hand: nodeHand, structs: nodeStructs,
			def: "roles=0P/0D/2M router=least-loaded", control: pinned.Name},
	}

	fmt.Printf("two-level ablation at %v, %d requests per run, held-out seed offset %d\n", slo, *requests, *heldOut)
	fmt.Printf("cost model: %s %s on %s, commit %s\n\n", m.Provenance.Model, m.Provenance.DType, m.Provenance.GPU, m.Provenance.Commit)
	var rows []row
	for _, sc := range scopes {
		for _, rg := range regimes {
			r := run(sc, rg, slo)
			rows = append(rows, r)
			printRow(r)
		}
	}
	if *jsonOut != "" {
		b, err := json.MarshalIndent(rows, "", "  ")
		check(err)
		check(os.WriteFile(*jsonOut, append(b, '\n'), 0o644))
	}
}

func run(sc scope, rg regime, slo timing.SLO) row {
	start := time.Now()
	ladder := timing.Ladder{Lo: 0.25, Hi: 64, Tol: 0.05, Runs: 2, Requests: *requests, SLO: slo}
	sim := &policysearch.Simulator{Config: sc.cfg, SLO: slo}
	search := &policysearch.RateEvaluator{Sim: sim, Ladder: ladder}
	held := &policysearch.RateEvaluator{Sim: sim, Ladder: ladder, Seed: *heldOut}
	var cells []policysearch.Cell
	for _, c := range caps {
		cells = append(cells, policysearch.Cell{Name: fmt.Sprintf("%s/cap%d", rg.name, c), Load: &rg.load, Cap: c})
	}
	r := row{Scope: sc.name, Regime: rg.name}
	for _, c := range cells {
		r.Cells = append(r.Cells, c.Name)
	}

	// The bar: the hand grid's per-cell best on held-out arrivals.
	hand, err := policysearch.Search(search, sc.hand, cells)
	check(err)
	handHeld, err := policysearch.Search(held, sc.hand, cells)
	check(err)
	for j := range cells {
		b := handHeld.CellBest[j]
		r.Bar = append(r.Bar, handHeld.Scores[b][j].Goodput)
		r.BarArm = append(r.BarArm, handHeld.Candidates[b].Name)
	}

	flatArm := func(name string, res *policysearch.Result) arm {
		a := arm{Name: name, Extracted: res.Candidates[res.Best].Name, Evaluations: len(res.Candidates) * len(cells)}
		for j := range cells {
			a.Search = append(a.Search, res.Scores[res.Best][j].Goodput)
		}
		return heldOutArm(a, held, res.Candidates[res.Best], cells, r.Bar)
	}
	r.Arms = append(r.Arms, flatArm("hand", hand))

	outer, err := policysearch.Search(search, policysearch.OuterOnly(sc.structs), cells)
	check(err)
	r.Arms = append(r.Arms, flatArm("outer-only", outer))

	innerAt := func(name, structure string) {
		for _, s := range sc.structs {
			if s.Name == structure {
				res, err := policysearch.Search(search, s.Inner, cells)
				check(err)
				r.Arms = append(r.Arms, flatArm(name, res))
				return
			}
		}
		log.Fatalf("%s: no structure %q", sc.name, structure)
	}
	innerAt("inner-only", sc.def)

	two, err := policysearch.TwoLevelSearch(search, sc.structs, cells)
	check(err)
	a := arm{Name: "two-level", Extracted: two.Best().Name, Evaluations: two.Evaluations}
	for j := range cells {
		a.Search = append(a.Search, two.Outer.Scores[two.Outer.Best][j].Goodput)
	}
	r.Arms = append(r.Arms, heldOutArm(a, held, two.Best(), cells, r.Bar))

	flat, err := policysearch.Search(search, policysearch.Flat(sc.structs), cells)
	check(err)
	r.Arms = append(r.Arms, flatArm("flat", flat))

	// Null control: a two-level search whose outer level holds only the
	// default structure must extract what inner-only extracts.
	for _, s := range sc.structs {
		if s.Name == sc.def {
			null, err := policysearch.TwoLevelSearch(search, []policysearch.Structure{s}, cells)
			check(err)
			a := arm{Name: "null:two-level-one-structure", Extracted: null.Best().Name, Evaluations: null.Evaluations}
			for j := range cells {
				a.Search = append(a.Search, null.Outer.Scores[null.Outer.Best][j].Goodput)
			}
			r.Arms = append(r.Arms, heldOutArm(a, held, null.Best(), cells, r.Bar))
		}
	}
	if sc.control != "" {
		innerAt("control:inner-only-at-"+sc.control, sc.control)
	}
	r.Elapsed = time.Since(start).Round(time.Millisecond).String()
	return r
}

func heldOutArm(a arm, held policysearch.Evaluator, c policysearch.Candidate, cells []policysearch.Cell, bar []float64) arm {
	a.WorstRatio = math.Inf(1)
	for j, cell := range cells {
		s, err := held.Evaluate(c, cell)
		check(err)
		a.HeldOut = append(a.HeldOut, s.Goodput)
		a.Total += s.Goodput
		if bar[j] > 0 {
			a.WorstRatio = math.Min(a.WorstRatio, s.Goodput/bar[j])
		}
	}
	if math.IsInf(a.WorstRatio, 1) {
		a.WorstRatio = -1
	}
	return a
}

func printRow(r row) {
	fmt.Printf("== %s %s (%s)\n", r.Scope, r.Regime, r.Elapsed)
	fmt.Printf("   hand bar (held-out):")
	for j := range r.Cells {
		fmt.Printf(" %s=%.3f [%s]", r.Cells[j], r.Bar[j], r.BarArm[j])
	}
	fmt.Println()
	fmt.Printf("   %-40s %6s %8s %-30s %s\n", "arm", "evals", "worst", "held-out goodput req/s", "extracted")
	for _, a := range r.Arms {
		g := ""
		for _, x := range a.HeldOut {
			g += fmt.Sprintf("%.3f ", x)
		}
		fmt.Printf("   %-40s %6d %8.3f %-30s %s\n", a.Name, a.Evaluations, a.WorstRatio, g, a.Extracted)
	}
	fmt.Println()
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
