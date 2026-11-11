package policysearch

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/goodput"
)

// planted is an Evaluator whose goodput per candidate and cell is fixed.
type planted map[string][]float64

func (p planted) Evaluate(c Candidate, cell Cell) (Score, error) {
	row, ok := p[c.Name]
	if !ok {
		return Score{}, fmt.Errorf("no row for %s", c.Name)
	}
	var j int
	if _, err := fmt.Sscanf(cell.Name, "cell%d", &j); err != nil || j >= len(row) {
		return Score{}, fmt.Errorf("bad cell %s", cell.Name)
	}
	return Score{Goodput: row[j], MetSLO: row[j] > 0}, nil
}

// inverted turns a score upside down: the worst candidate scores best.
type inverted struct{ planted }

func (e inverted) Evaluate(c Candidate, cell Cell) (Score, error) {
	sc, err := e.planted.Evaluate(c, cell)
	sc.Goodput = 100 - sc.Goodput
	return sc, err
}

func plantedSearch(t *testing.T, eval Evaluator, names []string, ncells int) string {
	t.Helper()
	var cands []Candidate
	for _, n := range names {
		cands = append(cands, Candidate{Name: n})
	}
	var cells []Cell
	for j := range ncells {
		cells = append(cells, Cell{Name: fmt.Sprintf("cell%d", j)})
	}
	res, err := Search(eval, cands, cells)
	if err != nil {
		t.Fatal(err)
	}
	return res.Candidates[res.Best].Name
}

func TestSearchFindsPlantedBest(t *testing.T) {
	tests := []struct {
		name  string
		table planted
		want  string
	}{
		{"best everywhere", planted{"a": {5, 5, 5}, "best": {6, 9, 7}, "c": {6, 1, 2}}, "best"},
		// best wins no cell and has the lower total, but its worst
		// shortfall (36%) is smallest; a total-goodput rule picks a.
		{"minimax over total", planted{"a": {11, 4}, "best": {7, 7}, "b": {4, 10}}, "best"},
		{"regret tie goes to total", planted{"a": {10, 5}, "best": {10, 6}, "c": {0, 0}}, "best"},
		{"cell nobody meets is ignored", planted{"a": {4, 0}, "best": {5, 0}}, "best"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var names []string
			for _, n := range []string{"a", "b", "c", "best"} {
				if _, ok := tt.table[n]; ok {
					names = append(names, n)
				}
			}
			ncells := len(tt.table["best"])
			if got := plantedSearch(t, tt.table, names, ncells); got != tt.want {
				t.Errorf("extracted %s, want %s", got, tt.want)
			}
		})
	}
}

// TestInvertedScoreLosesPlantedBest turns the score upside down: the
// search must then extract the worst candidate, which shows it reads the
// score rather than the candidates' order.
func TestInvertedScoreLosesPlantedBest(t *testing.T) {
	table := planted{"a": {5, 5, 5}, "best": {6, 9, 7}, "worst": {1, 1, 2}}
	names := []string{"a", "best", "worst"}
	if got := plantedSearch(t, table, names, 3); got != "best" {
		t.Fatalf("extracted %s, want best", got)
	}
	if got := plantedSearch(t, inverted{table}, names, 3); got != "worst" {
		t.Errorf("inverted score extracted %s, want worst", got)
	}
}

func TestSearchErrors(t *testing.T) {
	p := planted{"a": {1}}
	if _, err := Search(p, nil, []Cell{{Name: "cell0"}}); err == nil {
		t.Error("no candidates: want error")
	}
	if _, err := Search(p, []Candidate{{Name: "a"}}, nil); err == nil {
		t.Error("no cells: want error")
	}
	if _, err := Search(p, []Candidate{{Name: "x"}}, []Cell{{Name: "cell0"}}); err == nil {
		t.Error("evaluator error: want error")
	}
}

var testSLO = goodput.SLO{TTFTP99: time.Second, ITLP99: 35 * time.Millisecond}

func nodeSim(slo goodput.SLO) *Simulator {
	return &Simulator{Config: pdsim.DefaultSimConfig(pdsim.DefaultL4Llama1BCostModel(), pdsim.LevelNode, 2), SLO: slo}
}

func TestSimulatorScoresOnlyRunsMeetingSLO(t *testing.T) {
	c, err := NodeTheta{Mixed: 2, Router: "least-loaded"}.Candidate(2)
	if err != nil {
		t.Fatal(err)
	}
	cell := Cell{Name: "fixed/c16", Requests: pdsim.FixedWorkloadPointSet(1, 1), Concurrency: 16}
	met, err := nodeSim(testSLO).Evaluate(c, cell)
	if err != nil {
		t.Fatal(err)
	}
	if !met.MetSLO || met.Goodput != met.Metrics.ReqPerSec || met.Goodput <= 0 {
		t.Errorf("generous slo: met=%v goodput=%.2f req/s=%.2f, want met with goodput = req/s",
			met.MetSLO, met.Goodput, met.Metrics.ReqPerSec)
	}
	tight := goodput.SLO{TTFTP99: time.Second, ITLP99: time.Millisecond}
	miss, err := nodeSim(tight).Evaluate(c, cell)
	if err != nil {
		t.Fatal(err)
	}
	if miss.MetSLO || miss.Goodput != 0 {
		t.Errorf("1ms itl slo: met=%v goodput=%.2f (itl p99 %.1fms), want a miss scoring 0",
			miss.MetSLO, miss.Goodput, miss.Metrics.ITLP99MS)
	}
	if _, err := nodeSim(goodput.SLO{}).Evaluate(c, cell); err == nil {
		t.Error("zero slo: want error")
	}
}

func nodeCells() []Cell {
	var cells []Cell
	for _, c := range []int{16, 32, 64, 128} {
		cells = append(cells,
			Cell{Name: fmt.Sprintf("fixed/c%d", c), Requests: pdsim.FixedWorkloadPointSet(1, 2), Concurrency: c},
			Cell{Name: fmt.Sprintf("var/c%d", c), Requests: pdsim.VarWorkloadPointSet(1, 2), Concurrency: c})
	}
	return cells
}

// TestPinnedRouterLosesCells is the bar's control: a router that sends
// every request to one GPU must lose to the balanced router in every cell
// the balanced router serves within the SLO, and must not be extracted.
func TestPinnedRouterLosesCells(t *testing.T) {
	cands, err := NodeCandidates(2)
	if err != nil {
		t.Fatal(err)
	}
	pin, err := NodeTheta{Mixed: 2, Router: "pinned(0)"}.Candidate(2)
	if err != nil {
		t.Fatal(err)
	}
	cands = append(cands, pin)
	res, err := Search(nodeSim(testSLO), cands, nodeCells())
	if err != nil {
		t.Fatal(err)
	}
	p := len(cands) - 1
	ll := -1
	for i, c := range cands {
		if c.Name == "roles=0P/0D/2M router=least-loaded" {
			ll = i
		}
	}
	var served int
	for j, cell := range res.Cells {
		bal, pinned := res.Scores[ll][j].Goodput, res.Scores[p][j].Goodput
		if bal == 0 {
			continue
		}
		served++
		if pinned > 0.95*bal {
			t.Errorf("%s: pinned goodput %.2f, balanced %.2f: want pinned more than 5%% lower", cell.Name, pinned, bal)
		}
	}
	if served == 0 {
		t.Fatalf("balanced router met the slo in no cell; the control cannot see a loss\n%s", res.Table(testSLO))
	}
	if res.Best == p {
		t.Errorf("extracted the pinned router\n%s", res.Table(testSLO))
	}
}

// TestTransferDelayReachesPrediction plants 1 ms per KV hand-off: the
// split arm's TTFT must grow by about that much and its goodput must not
// rise.
func TestTransferDelayReachesPrediction(t *testing.T) {
	c, err := NodeTheta{Prefill: 1, Decode: 1}.Candidate(2)
	if err != nil {
		t.Fatal(err)
	}
	cell := Cell{Name: "fixed/c16", Requests: pdsim.FixedWorkloadPointSet(1, 1), Concurrency: 16}
	base := nodeSim(testSLO)
	slow := nodeSim(testSLO)
	slow.Config.Model = slow.Config.Model.Clone()
	slow.Config.Model.NodeKVOverheadMS++
	b, err := base.Evaluate(c, cell)
	if err != nil {
		t.Fatal(err)
	}
	s, err := slow.Evaluate(c, cell)
	if err != nil {
		t.Fatal(err)
	}
	if d := s.Metrics.TTFTP50MS - b.Metrics.TTFTP50MS; d < 0.5 {
		t.Errorf("ttft p50 moved %.2fms under a 1ms hand-off delay, want about 1ms", d)
	}
	if s.Metrics.KVTransferTotalMS <= b.Metrics.KVTransferTotalMS {
		t.Errorf("kv transfer total %.1fms, base %.1fms: want it to grow", s.Metrics.KVTransferTotalMS, b.Metrics.KVTransferTotalMS)
	}
	if s.Goodput > b.Goodput {
		t.Errorf("goodput rose from %.2f to %.2f under a hand-off delay", b.Goodput, s.Goodput)
	}
}

func TestSimulatorReportsPlannerError(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	planner, err := continuousbatch.NewStepPlanner(m, 40, []int{64}, 64)
	if err != nil {
		t.Fatal(err)
	}
	cfg := pdsim.DefaultSimConfig(m, pdsim.LevelNode, 2)
	cfg.Planner = planner
	sim := &Simulator{Config: cfg, SLO: testSLO}
	cell := Cell{Name: "c4", Requests: pdsim.FixedWorkloadPointSet(1, 1)[:8], Concurrency: 4}
	if _, err := sim.Evaluate(Candidate{Name: "mixed", Policy: pdsim.NewStaticMixedPolicy()}, cell); err == nil || !strings.Contains(err.Error(), "single-GPU") {
		t.Fatalf("Evaluate = %v, want the planner error", err)
	}
}
