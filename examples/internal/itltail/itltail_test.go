package itltail

import (
	"math"
	"strings"
	"testing"
)

func step(id uint64, mut func(*Step)) Step {
	s := Step{ID: id, WallMs: 11.1, GPUMs: 11.0, DecodeRows: 16, GraphOrEager: "graph_hit"}
	if mut != nil {
		mut(&s)
	}
	return s
}

// TestClassify checks each rule, in the order lane 58 applies them.
func TestClassify(t *testing.T) {
	const base = 11.0
	tests := []struct {
		name    string
		st      Step
		itl     float64
		prev    float64 // neighbouring gap; 0 means the same as itl
		want    string
		joined  bool
		factors []string
	}{
		{"host stall wins over prompt rows", step(2, func(s *Step) { s.WallMs, s.PromptRows = 17, 300 }), 17, 0, HostStall, true, []string{"any_prompt_rows_H1_H2", "H4_host_or_sse_stall"}},
		{"graph capture", step(2, func(s *Step) { s.WallMs, s.GraphOrEager = 14.3, "graph_capture"; s.HostPhases.GraphCaptureUs = 3264 }), 14.3, 0, GraphCapture, true, []string{"H3_graph_capture_or_miss"}},
		{"capture smaller than the prompt cost", step(2, func(s *Step) {
			s.GPUMs, s.WallMs, s.PromptRows, s.GraphOrEager = 20, 21.1, 300, "graph_capture"
			s.HostPhases.GraphCaptureUs = 1000
		}), 21.1, 0, SinglePrompt, true, nil},
		{"burst of prompts", step(2, func(s *Step) { s.GPUMs, s.WallMs, s.PromptRows, s.PromptIDs = 20, 20.1, 463, []string{"a", "b"} }), 20.1, 0, BurstAdmission, true, []string{"H1_burst_or_wave_prefill"}},
		{"burst by pending prompts", step(2, func(s *Step) { s.GPUMs, s.WallMs, s.PromptRows, s.PendingPrompts = 20, 20.1, 100, 2 }), 20.1, 0, BurstAdmission, true, nil},
		{"one prompt", step(2, func(s *Step) { s.GPUMs, s.WallMs, s.PromptRows, s.PromptIDs = 16, 16.1, 261, []string{"a"} }), 16.1, 0, SinglePrompt, true, nil},
		{"eager decode is not a capture", step(2, func(s *Step) { s.GraphOrEager, s.WallMs = "eager", 14.4 }), 14.4, 0, HostStall, true, nil},
		{"chunked neighbour", step(2, nil), 22, 0.5, ClientChunking, true, []string{"H6_sse_multi_token_chunk"}},
		{"client excess before a slow gpu", step(2, func(s *Step) { s.GPUMs, s.WallMs = 11.5, 11.6 }), 13, 0, HostStall, true, []string{"H4_host_or_sse_stall"}},
		{"slow gpu", step(2, func(s *Step) { s.GPUMs, s.WallMs = 11.5, 11.6 }), 11.6, 0, GPUClockDip, true, []string{"H5_gpu_clock_power_scaling"}},
		// Nothing is wrong with this step, and it still gets a cause.
		{"nothing wrong", step(2, nil), 11.1, 0, HostStall, true, nil},
		{"no step record", Step{ID: 3}, 30, 0, Unjoined, false, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prev := tt.prev
			if prev == 0 {
				prev = tt.itl
			}
			samples := []Sample{
				{ReqID: "r", TokenIdx: 1, ITLMs: prev, CurrStepID: 1},
				{ReqID: "r", TokenIdx: 2, ITLMs: tt.itl, PrevStepID: 1, CurrStepID: 2},
			}
			Classify(samples, map[uint64]Step{1: step(1, nil), tt.st.ID: tt.st}, base)
			s := samples[1]
			if s.Cause != tt.want {
				t.Fatalf("cause %s, want %s (%+v)", s.Cause, tt.want, s)
			}
			for _, f := range tt.factors {
				if !s.Factors[f] {
					t.Errorf("factor %s not set: %v", f, s.Factors)
				}
			}
			if tt.joined && (s.WallMs != tt.st.WallMs || s.PromptRows != tt.st.PromptRows) {
				t.Errorf("step fields not copied: %+v", s)
			}
		})
	}
}

// TestClassifyNeighbours checks that a neighbouring gap counts only within
// the same request.
func TestClassifyNeighbours(t *testing.T) {
	steps := map[uint64]Step{1: step(1, nil), 2: step(2, nil)}
	samples := []Sample{
		{ReqID: "a", TokenIdx: 5, ITLMs: 0.5, CurrStepID: 1},
		{ReqID: "b", TokenIdx: 1, ITLMs: 22, CurrStepID: 2},
	}
	Classify(samples, steps, 11)
	if samples[1].Cause == ClientChunking {
		t.Error("another request's short gap counted as a neighbour")
	}
}

func TestBaseline(t *testing.T) {
	steps := map[uint64]Step{
		1: step(1, func(s *Step) { s.GPUMs = 10 }),
		2: step(2, func(s *Step) { s.GPUMs = 12 }),
		3: step(3, func(s *Step) { s.GPUMs = 30; s.PromptRows = 5 }),
		4: step(4, func(s *Step) { s.GPUMs = 40; s.GraphOrEager = "graph_capture" }),
		5: step(5, func(s *Step) { s.GPUMs = 50; s.DecodeRows = 4 }),
	}
	if got := Baseline(steps, 16); got != 11 {
		t.Errorf("Baseline = %v, want 11", got)
	}
	// lane 58's script assumed 11 ms.
	if got := Baseline(steps, 8); got != 11.0 {
		t.Errorf("Baseline with no matching step = %v, want 11", got)
	}
}

func TestReadSteps(t *testing.T) {
	steps, err := ReadSteps(strings.NewReader(`{"step_id":3,"wall_ms":11,"host_phases":{"graph_capture_us":5}}

{"kind":"admission","step_id":0}
{"step_id":4,"prompt_ids":["x"],"extra":1}
`))
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != 2 || steps[3].HostPhases.GraphCaptureUs != 5 || steps[4].PromptIDs[0] != "x" {
		t.Errorf("steps = %+v", steps)
	}
	if _, err := ReadSteps(strings.NewReader("{\"step_id\":1}\nnot json\n")); err == nil {
		t.Error("a bad line was skipped")
	}
}

func TestJoin(t *testing.T) {
	got := Join([]Request{
		{ServerReqID: "a", ITL: []float64{0.011, 0.012}, TokenStepIDs: []uint64{7, 8, 9}},
		{ServerReqID: "b", Error: "eof", ITL: []float64{1}},
		{ServerReqID: "c", ITL: []float64{0.02}, TokenStepIDs: []uint64{4}},
	})
	want := []Sample{
		{ReqIdx: 0, ReqID: "a", TokenIdx: 1, ITLMs: 11, PrevStepID: 7, CurrStepID: 8},
		{ReqIdx: 0, ReqID: "a", TokenIdx: 2, ITLMs: 12, PrevStepID: 8, CurrStepID: 9},
		{ReqIdx: 2, ReqID: "c", TokenIdx: 1, ITLMs: 20, PrevStepID: 4},
	}
	if len(got) != len(want) {
		t.Fatalf("got %d samples, want %d", len(got), len(want))
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.ReqIdx != w.ReqIdx || g.ReqID != w.ReqID || g.TokenIdx != w.TokenIdx || math.Abs(g.ITLMs-w.ITLMs) > 1e-9 || g.PrevStepID != w.PrevStepID || g.CurrStepID != w.CurrStepID {
			t.Errorf("sample %d = %+v, want %+v", i, g, w)
		}
	}
}

func TestSummarize(t *testing.T) {
	steps := map[uint64]Step{}
	var samples []Sample
	for i := uint64(1); i <= 100; i++ {
		st := step(i, nil)
		switch i {
		case 40:
			st.WallMs, st.GPUMs, st.PromptRows = 30.1, 30, 400
		case 80:
			st.WallMs = 30.1 // host stall
		}
		steps[i] = st
		samples = append(samples, Sample{ReqID: "r", TokenIdx: int(i), ITLMs: st.WallMs, CurrStepID: i})
	}
	Classify(samples, steps, Baseline(steps, 16))
	a, err := Summarize(samples, Baseline(steps, 16), 16)
	if err != nil {
		t.Fatal(err)
	}
	if a.Samples != 100 || a.Max != 30.1 || a.WithPromptRowsPct != 1 || a.P50 != 11.1 {
		t.Errorf("attribution %+v", a)
	}
	b := a.AboveP99
	if b.Count != 2 || b.PrimaryCounts[SinglePrompt] != 1 || b.PrimaryCounts[HostStall] != 1 || b.PrimarySharePct[SinglePrompt] != 50 {
		t.Errorf("p99 tail %+v", b)
	}
	if len(b.Worst) != 2 || b.Worst[0].ITLMs != 30.1 || b.Worst[0].Excess != nil {
		t.Errorf("worst %+v", b.Worst)
	}
	var sum float64
	for _, v := range b.ExcessSharePct {
		sum += v
	}
	if math.Abs(sum-100) > 1e-9 {
		t.Errorf("excess shares sum to %v", sum)
	}
	if _, err := Summarize(nil, 11, 16); err == nil {
		t.Error("summarized no samples")
	}
}

// TestTailRounding checks that tail membership is decided on ITLs rounded
// to the microsecond, as lane 58's script decided it.
func TestTailRounding(t *testing.T) {
	samples := []Sample{{ITLMs: 1}, {ITLMs: 10.0004}, {ITLMs: 10.0001}}
	thr, tail := Tail(samples, 1)
	if thr != 10 || len(tail) != 2 {
		t.Errorf("threshold %v, tail %d; want 10 and 2 tied samples", thr, len(tail))
	}
}
