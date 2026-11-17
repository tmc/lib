package policysearch

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

func TestGPUThetaEncoding(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	tests := []struct {
		in   string
		want GPUTheta
	}{
		{"mixed chunk=256", GPUTheta{Chunk: 256}},
		{"mixed chunk=512", GPUTheta{Chunk: 512}},
		{"green decode_sms=16", GPUTheta{Green: true, DecodeSMs: 16}},
	}
	for _, tt := range tests {
		got, err := ParseGPUTheta(tt.in)
		if err != nil || got != tt.want {
			t.Errorf("ParseGPUTheta(%q) = %+v, %v; want %+v", tt.in, got, err, tt.want)
			continue
		}
		if s := got.String(); s != tt.in {
			t.Errorf("String() = %q, want %q", s, tt.in)
		}
		if _, err := got.Candidate(m); err != nil {
			t.Errorf("%s.Candidate: %v", tt.in, err)
		}
	}
	for _, s := range []string{"", "mixed", "mixed chunk=", "mixed chunk=12x", "green decode_sms=16 chunk=4", "split decode_sms=16"} {
		if th, err := ParseGPUTheta(s); err == nil {
			t.Errorf("ParseGPUTheta(%q) = %+v, want error", s, th)
		}
	}
	for _, th := range []GPUTheta{{Chunk: 0}, {Chunk: -1}, {Green: true, DecodeSMs: 0}, {Green: true, DecodeSMs: 12}, {Green: true, DecodeSMs: 56}} {
		if _, err := th.Candidate(m); err == nil {
			t.Errorf("%s.Candidate: want error", th)
		}
	}
}

func TestHandGrid(t *testing.T) {
	cands, err := HandGrid(pdsim.DefaultL4Llama1BCostModel())
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"mixed chunk=64", "mixed chunk=128", "mixed chunk=256", "mixed chunk=384", "mixed chunk=512",
		"mixed chunk=1024", "mixed chunk=2048",
		"green decode_sms=8", "green decode_sms=16", "green decode_sms=24",
		"green decode_sms=32", "green decode_sms=40", "green decode_sms=48",
	}
	if len(cands) != len(want) {
		t.Fatalf("got %d candidates, want %d", len(cands), len(want))
	}
	for i, c := range cands {
		if c.Name != want[i] {
			t.Errorf("candidate %d = %q, want %q", i, c.Name, want[i])
		}
	}
}

// TestChunkReachesSimulator checks that the chunk is what the simulator
// runs: a smaller chunk must lower ITL p99 and raise TTFT p99 at c=16.
func TestChunkReachesSimulator(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: testSLO}
	cell := Cell{Name: "fixed/c16", Requests: pdsim.FixedWorkloadPointSet(1, 1), Concurrency: 16}
	run := func(chunk int) pdsim.SimMetrics {
		c, err := GPUTheta{Chunk: chunk}.Candidate(m)
		if err != nil {
			t.Fatal(err)
		}
		sc, err := sim.Evaluate(c, cell)
		if err != nil {
			t.Fatal(err)
		}
		return sc.Metrics
	}
	small, full := run(64), run(512)
	if !(small.ITLP99MS < full.ITLP99MS && small.TTFTP99MS > full.TTFTP99MS) {
		t.Errorf("chunk 64: itl p99 %.1fms ttft p99 %.0fms; chunk 512: %.1fms %.0fms; want lower itl and higher ttft",
			small.ITLP99MS, small.TTFTP99MS, full.ITLP99MS, full.TTFTP99MS)
	}
}

func gpuCells() []Cell {
	var cells []Cell
	for _, c := range []int{1, 2, 4, 8, 16, 32, 64} {
		cells = append(cells,
			Cell{Name: fmt.Sprintf("fixed/c%d", c), Requests: pdsim.FixedWorkloadPointSet(1, 1), Concurrency: c},
			Cell{Name: fmt.Sprintf("var/c%d", c), Requests: pdsim.VarWorkloadPointSet(1, 1), Concurrency: c})
	}
	return cells
}

// TestBadThetaLosesCells is the bar's control on one GPU: the smallest
// decode partition must fall short of the per-cell hand best in every cell
// that best serves within the SLO.
func TestBadThetaLosesCells(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	// This control tests the ranking, not calibration: mark the split
	// coefficients measured so green candidates are scored, not rejected.
	m.Envelope.GreenSplitSource = "control: treated as measured"
	cands, err := HandGrid(m)
	if err != nil {
		t.Fatal(err)
	}
	slo := timing.SLO{TTFTP99: time.Second, ITLP99: 35 * time.Millisecond}
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: slo}
	res, err := Search(sim, cands, gpuCells())
	if err != nil {
		t.Fatal(err)
	}
	bad := -1
	for i, c := range cands {
		if c.Name == "green decode_sms=8" {
			bad = i
		}
	}
	var served int
	for j, cell := range res.Cells {
		best := res.Scores[res.CellBest[j]][j].Goodput
		if best == 0 {
			continue
		}
		served++
		if g := res.Scores[bad][j].Goodput; g > 0.95*best {
			t.Errorf("%s: decode_sms=8 goodput %.2f, hand best %.2f: want more than 5%% lower", cell.Name, g, best)
		}
	}
	if served == 0 || res.Best == bad {
		t.Errorf("served %d cells, extracted %s\n%s", served, res.Candidates[res.Best].Name, res.Table(slo))
	}
}

// TestChunkAboveStepCap checks that a chunk above the model's 512-row step
// cap raises the cap: a burst of eight 200-400 token prompts needs fewer
// prefill steps at chunk 2048 than at chunk 512.
func TestChunkAboveStepCap(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: testSLO}
	cell := Cell{Name: "fixed/c8", Requests: pdsim.FixedWorkloadPointSet(1, 1)[:8], Concurrency: 8}
	steps := func(chunk int) int {
		c, err := GPUTheta{Chunk: chunk}.Candidate(m)
		if err != nil {
			t.Fatal(err)
		}
		sc, err := sim.Evaluate(c, cell)
		if err != nil {
			t.Fatal(err)
		}
		return sc.Metrics.PrefillSteps
	}
	if s512, s2048 := steps(512), steps(2048); s2048 >= s512 {
		t.Errorf("prefill steps: chunk 2048 %d, chunk 512 %d; want fewer at 2048", s2048, s512)
	}
	if m.MaxStepRows != 512 {
		t.Errorf("evaluating a chunk changed the shared model's step cap to %d", m.MaxStepRows)
	}
}

// TestExtrapolatedRunScoresNoGoodput checks that a run taking steps outside
// the cost model's envelope is rejected even when it meets the SLO, and
// that a model with no envelope is reported as owed.
func TestExtrapolatedRunScoresNoGoodput(t *testing.T) {
	loose := timing.SLO{TTFTP99: time.Hour, ITLP99: time.Hour}
	cell := Cell{Name: "long/c8", Requests: pdsim.GenerateServebenchSet("extrap", 1, 1, 8, pdsim.FixedDist(1500), pdsim.FixedDist(8)), Concurrency: 8}
	eval := func(m *pdsim.CostModel, chunk int) (*Result, Score) {
		t.Helper()
		c, err := GPUTheta{Chunk: chunk}.Candidate(m)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Search(&Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: loose}, []Candidate{c}, []Cell{cell})
		if err != nil {
			t.Fatal(err)
		}
		return res, res.Scores[0][0]
	}
	m := pdsim.DefaultL4Llama1BCostModel()
	if _, sc := eval(m, 512); sc.Extrapolated || !sc.MetSLO || sc.Goodput <= 0 {
		t.Fatalf("chunk 512: %+v, want measured goodput", sc)
	}
	res, sc := eval(m, 2048)
	if !sc.Extrapolated || !sc.MetSLO || sc.Goodput != 0 {
		t.Fatalf("chunk 2048: extrapolated=%v met=%v goodput=%g, want rejected", sc.Extrapolated, sc.MetSLO, sc.Goodput)
	}
	if tab := res.Table(loose); !strings.Contains(tab, "extrap") {
		t.Fatalf("table does not mark the extrapolated run:\n%s", tab)
	}
	res, sc = eval(m.ScaleModel("estimate", 2, 2), 512)
	if !sc.Metrics.EnvelopeOwed || !strings.Contains(res.Table(loose), "envelope owed") {
		t.Fatalf("scaled model: owed=%v\n%s", sc.Metrics.EnvelopeOwed, res.Table(loose))
	}
}

// TestGreenSplitRejectedWithoutFit checks that with no recorded fit of the
// split coefficients a green candidate scores no goodput.
func TestGreenSplitRejectedWithoutFit(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	c, err := GPUTheta{Green: true, DecodeSMs: 32}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	loose := timing.SLO{TTFTP99: time.Hour, ITLP99: time.Hour}
	sc, err := (&Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: loose}).Evaluate(c, gpuCells()[0])
	if err != nil {
		t.Fatal(err)
	}
	if !sc.Extrapolated || !sc.Metrics.EnvelopeOwed || sc.Goodput != 0 {
		t.Fatalf("green candidate: extrapolated %v owed %v goodput %g, want rejected", sc.Extrapolated, sc.Metrics.EnvelopeOwed, sc.Goodput)
	}
}
