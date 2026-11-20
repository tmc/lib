package llmbench

import (
	"bytes"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func ms(xs ...float64) []time.Duration {
	d := make([]time.Duration, len(xs))
	for i, x := range xs {
		d[i] = time.Duration(x * float64(time.Millisecond))
	}
	return d
}

func TestRunValidate(t *testing.T) {
	tests := []struct {
		name    string
		run     Run
		wantErr string
	}{
		{"ok", Run{Emissions: ms(10, 20, 30), Tokens: []int{1, 2, 3}}, ""},
		{"one emission", Run{Emissions: ms(10), Tokens: []int{1}}, "need at least 2"},
		{"token count", Run{Emissions: ms(10, 20), Tokens: []int{1}}, "1 tokens for 2 emissions"},
		{"zero first", Run{Emissions: ms(0, 20), Tokens: []int{1, 2}}, "first emission"},
		{"decreasing", Run{Emissions: ms(10, 30, 20), Tokens: []int{1, 2, 3}}, "precedes"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.run.Validate()
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("Validate() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Validate() = %v, want error containing %q", err, tt.wantErr)
			}
		})
	}
}

func TestRunTiming(t *testing.T) {
	r := Run{Emissions: ms(800, 840, 880, 921), Tokens: []int{1, 2, 3, 4}}
	if got, want := r.TTFT(), 800*time.Millisecond; got != want {
		t.Errorf("TTFT() = %v, want %v", got, want)
	}
	if got, want := r.TPOT(), 40333333*time.Nanosecond; got != want {
		t.Errorf("TPOT() = %v, want %v", got, want)
	}
}

func TestProcessValidate(t *testing.T) {
	good := Run{Emissions: ms(10, 20), Tokens: []int{1, 2}}
	other := Run{Emissions: ms(10, 20), Tokens: []int{1, 3}}
	if err := (&Process{}).Validate(); err == nil {
		t.Error("Validate() with no runs = nil, want error")
	}
	if err := (&Process{Warm: []Run{good, good}}).Validate(); err != nil {
		t.Errorf("Validate() = %v, want nil", err)
	}
	if err := (&Process{Warm: []Run{good, other}}).Validate(); err == nil {
		t.Error("Validate() with differing tokens = nil, want error")
	}
}

func TestProcessMedian(t *testing.T) {
	p := &Process{Warm: []Run{
		{Emissions: ms(30, 40), Tokens: []int{1, 2}},
		{Emissions: ms(10, 30), Tokens: []int{1, 2}},
		{Emissions: ms(20, 25), Tokens: []int{1, 2}},
		{Emissions: ms(40, 41), Tokens: []int{1, 2}},
	}}
	if got, want := p.TTFT(), 25*time.Millisecond; got != want {
		t.Errorf("TTFT() = %v, want %v", got, want)
	}
	if got, want := p.TPOT(), 7500*time.Microsecond; got != want {
		t.Errorf("TPOT() = %v, want %v", got, want)
	}
}

// luminalJSON has the shape of a Luminal llm_chat benchmark report with
// synthetic values.
const luminalJSON = `{
  "model": "Llama3",
  "source": {"repo": "example/model", "revision": "abc123"},
  "dtype": "F32",
  "parameter_dtype": "Bf16",
  "compute_dtype": "F32",
  "input_tokens": 3,
  "output_tokens": 3,
  "prefill_chunk": 8,
  "search_generations": 2,
  "search_population": 4,
  "ignore_eos": true,
  "compile_seconds": 51.9,
  "future_field": {"anything": 1},
  "prompt_tokens": [10, 11, 12],
  "runs": [
    {"run": 0, "warm": false, "emission_timestamps_ms": [9000, 9300, 9600], "generated_tokens": [5, 6, 7]},
    {"run": 1, "warm": true, "emission_timestamps_ms": [600.5, 840.5, 1080.5], "generated_tokens": [5, 6, 7]},
    {"run": 2, "warm": true, "emission_timestamps_ms": [610, 850, 1090], "generated_tokens": [5, 6, 7]}
  ]
}`

func TestParseLuminal(t *testing.T) {
	p, cfg, err := ParseLuminal(strings.NewReader(luminalJSON))
	if err != nil {
		t.Fatal(err)
	}
	if p.Arm != "luminal" || len(p.Warm) != 2 || len(p.Prompt) != 3 {
		t.Fatalf("ParseLuminal: arm %q, %d warm runs, %d prompt tokens; want luminal, 2, 3", p.Arm, len(p.Warm), len(p.Prompt))
	}
	if got, want := p.Warm[0].TTFT(), 600500*time.Microsecond; got != want {
		t.Errorf("warm run 0 TTFT = %v, want %v", got, want)
	}
	if got, want := p.TPOT(), 240*time.Millisecond; got != want {
		t.Errorf("TPOT() = %v, want %v", got, want)
	}
	if cfg.DType != "F32" || cfg.ParameterDType != "Bf16" || cfg.ComputeDType != "F32" || cfg.Revision != "abc123" || cfg.PrefillChunk != 8 || cfg.CompileSeconds != 51.9 {
		t.Errorf("config = %+v", cfg)
	}
}

func TestParseLuminalErrors(t *testing.T) {
	tests := []struct {
		name, edit, with, wantErr string
		all                       bool // replace every occurrence
	}{
		{"no prompt", `"prompt_tokens": [10, 11, 12]`, `"prompt_tokens": []`, "no prompt_tokens", false},
		{"no warm runs", `"warm": true`, `"warm": false`, "no warm runs", true},
		{"negative time", `[600.5,`, `[-1,`, "emission 0", false},
		{"token mismatch", `"generated_tokens": [5, 6, 7]}
  ]`, `"generated_tokens": [5, 6, 8]}
  ]`, "different tokens", false},
		{"output count", `"output_tokens": 3`, `"output_tokens": 4`, "output_tokens 4", false},
		{"syntax", `"runs"`, `"runs`, "parse luminal report", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if !strings.Contains(luminalJSON, tt.edit) {
				t.Fatalf("fixture does not contain %q", tt.edit)
			}
			n := 1
			if tt.all {
				n = -1
			}
			_, _, err := ParseLuminal(strings.NewReader(strings.Replace(luminalJSON, tt.edit, tt.with, n)))
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("ParseLuminal = %v, want error containing %q", err, tt.wantErr)
			}
		})
	}
}

// proc returns a process whose warm runs all have the given TPOT in
// milliseconds.
func proc(tpot float64) *Process {
	return &Process{Warm: []Run{{Emissions: ms(100, 100+tpot, 100+2*tpot), Tokens: []int{1, 2, 3}}}}
}

func procs(tpots ...float64) []*Process {
	ps := make([]*Process, len(tpots))
	for i, x := range tpots {
		ps[i] = proc(x)
	}
	return ps
}

func TestMinBlocks(t *testing.T) {
	// MinBlocks is the smallest block count whose attainable coverage
	// reaches Level.
	if AttainableCoverage(MinBlocks) < Level || AttainableCoverage(MinBlocks-1) >= Level {
		t.Errorf("coverage at %d blocks %v, at %d %v; Level %v", MinBlocks, AttainableCoverage(MinBlocks),
			MinBlocks-1, AttainableCoverage(MinBlocks-1), Level)
	}
	for _, tt := range []struct {
		n    int
		want float64
	}{{0, 0}, {1, 0}, {2, 0.5}, {3, 0.75}, {4, 0.875}, {6, 0.96875}} {
		if got := AttainableCoverage(tt.n); got != tt.want {
			t.Errorf("AttainableCoverage(%d) = %v, want %v", tt.n, got, tt.want)
		}
	}
}

func TestSchedule(t *testing.T) {
	if got, want := Schedule(2), "ABBAABBA"; got != want {
		t.Errorf("Schedule(2) = %q, want %q", got, want)
	}
}

func TestCompare(t *testing.T) {
	tpot := (*Process).TPOT
	// The A/A pair differs by under 1%; the candidate is 20% faster.
	aaA := procs(200, 201, 199, 200, 200, 202, 201, 199, 200, 201, 199, 200)
	aaB := procs(201, 199, 200, 201, 199, 200, 200, 201, 201, 200, 199, 200)
	aa, err := Compare(aaA, aaB, tpot)
	if err != nil {
		t.Fatal(err)
	}
	floor, err := Floor(aa)
	if err != nil {
		t.Fatal(err)
	}
	if floor <= 0 || floor > 0.02 {
		t.Fatalf("Floor = %v, want in (0, 0.02]", floor)
	}
	if aa.Beats(floor) {
		t.Errorf("A/A comparison %+v beats its own floor %v", aa, floor)
	}

	fast, err := Compare(aaA, procs(167, 166, 168, 167, 166, 167, 168, 167, 167, 166, 168, 167), tpot)
	if err != nil {
		t.Fatal(err)
	}
	if !fast.Beats(floor) || fast.Wins != 6 || fast.Blocks != 6 {
		t.Errorf("faster candidate: %+v, floor %v; want Beats, 6 wins of 6 blocks", fast, floor)
	}
	if math.Abs(fast.Ratio-1.2) > 0.01 {
		t.Errorf("faster candidate ratio = %v, want about 1.2", fast.Ratio)
	}

	slow, err := Compare(aaA, procs(220, 221, 219, 220, 220, 222, 221, 219, 220, 221, 219, 220), tpot)
	if err != nil {
		t.Fatal(err)
	}
	if slow.Beats(floor) || slow.NotWorse(floor) {
		t.Errorf("slower candidate: %+v, floor %v; want neither Beats nor NotWorse", slow, floor)
	}
}

func TestCompareErrors(t *testing.T) {
	tpot := (*Process).TPOT
	if _, err := Compare(procs(1, 2), procs(1), tpot); err == nil {
		t.Error("Compare with unequal counts = nil, want error")
	}
	if _, err := Compare(procs(1), procs(1), tpot); err == nil {
		t.Error("Compare with odd counts = nil, want error")
	}
	six := func() []*Process { return procs(1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2) }
	bad := six()
	bad[1].Warm = nil
	if _, err := Compare(six(), bad, tpot); err == nil {
		t.Error("Compare with an invalid process = nil, want error")
	}
	for n := 1; n < MinBlocks; n++ {
		a := six()[:2*n]
		_, err := Compare(a, six()[:2*n], tpot)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("need at least %d", MinBlocks)) {
			t.Errorf("Compare with %d blocks: err = %v, want a refusal naming the minimum", n, err)
		}
	}
	if _, err := Compare(six(), six(), tpot); err != nil {
		t.Errorf("Compare with %d blocks: %v", MinBlocks, err)
	}
	if _, err := Floor(); err == nil {
		t.Error("Floor() = nil, want error")
	}
}

func TestCompareLogits(t *testing.T) {
	ref := [][]float32{{1, -2, 30}, {0.5, 0, -100}}
	// Allowed error per element: 0.005 + 0.0005*|ref|.
	tests := []struct {
		name     string
		got      [][]float32
		wantOK   bool
		wantFail []int
	}{
		{"exact", [][]float32{{1, -2, 30}, {0.5, 0, -100}}, true, nil},
		{"within", [][]float32{{1.004, -2.005, 30.019}, {0.5, 0.0049, -100.05}}, true, nil},
		{"one element over", [][]float32{{1, -2, 30}, {0.5, 0.0052, -100}}, false, []int{1, 1}},
		{"relative term", [][]float32{{1, -2, 30.021}, {0.5, 0, -100}}, false, []int{0, 2}},
		{"rows shifted", [][]float32{{0.5, 0, -100}, {1, -2, 30}}, false, []int{0, 0}},
		{"nan", [][]float32{{1, -2, float32(math.NaN())}, {0.5, 0, -100}}, false, []int{0, 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := CompareLogits(ref, tt.got, LuminalTolerance)
			if err != nil {
				t.Fatal(err)
			}
			if rep.OK() != tt.wantOK {
				t.Fatalf("OK() = %v, want %v (report %+v)", rep.OK(), tt.wantOK, rep)
			}
			if !tt.wantOK && (rep.FirstFail[0] != tt.wantFail[0] || rep.FirstFail[1] != tt.wantFail[1]) {
				t.Errorf("FirstFail = %v, want %v", rep.FirstFail, tt.wantFail)
			}
		})
	}
	if _, err := CompareLogits(ref, ref[:1], LuminalTolerance); err == nil {
		t.Error("CompareLogits with a missing row = nil, want error")
	}
	if _, err := CompareLogits(ref, [][]float32{{1, -2}, {0.5, 0, -100}}, LuminalTolerance); err == nil {
		t.Error("CompareLogits with a short row = nil, want error")
	}
}

func TestLogitsRoundTrip(t *testing.T) {
	rows := [][]float32{{1, -2.5, float32(math.Inf(1))}, {0, 3, 4}}
	var buf bytes.Buffer
	if err := WriteLogits(&buf, rows); err != nil {
		t.Fatal(err)
	}
	got, err := ReadLogits(bytes.NewReader(buf.Bytes()), 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0][1] != -2.5 || !math.IsInf(float64(got[0][2]), 1) || got[1][2] != 4 {
		t.Errorf("ReadLogits = %v, want %v", got, rows)
	}
	if _, err := ReadLogits(bytes.NewReader(buf.Bytes()[:13]), 3); err == nil {
		t.Error("ReadLogits with a partial row = nil, want error")
	}
}

func TestResultRules(t *testing.T) {
	tests := []struct {
		name          string
		r             Result
		floor         float64
		beats, notBad bool
	}{
		{"interval clears floor", Result{Ratio: 1.2, Interval: timing.Interval{Lo: 1.1, Hi: 1.3}}, 0.05, true, true},
		{"median clears, interval does not", Result{Ratio: 1.1, Interval: timing.Interval{Lo: 1.01, Hi: 1.2}}, 0.05, false, true},
		{"within floor below 1", Result{Ratio: 0.99, Interval: timing.Interval{Lo: 0.96, Hi: 1.02}}, 0.05, false, true},
		{"median within floor, interval not", Result{Ratio: 0.99, Interval: timing.Interval{Lo: 0.9, Hi: 1.05}}, 0.05, false, false},
		{"slower beyond floor", Result{Ratio: 0.9, Interval: timing.Interval{Lo: 0.85, Hi: 0.95}}, 0.05, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.r.Beats(tt.floor); got != tt.beats {
				t.Errorf("Beats(%v) = %v, want %v", tt.floor, got, tt.beats)
			}
			if got := tt.r.NotWorse(tt.floor); got != tt.notBad {
				t.Errorf("NotWorse(%v) = %v, want %v", tt.floor, got, tt.notBad)
			}
		})
	}
}

func TestFloorBothSides(t *testing.T) {
	f, err := Floor(
		Result{Interval: timing.Interval{Lo: 0.99, Hi: 1.01}},
		Result{Interval: timing.Interval{Lo: 0.97, Hi: 1.005}},
	)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(f-0.03) > 1e-12 {
		t.Errorf("Floor = %v, want 0.03 (the low side of the second interval)", f)
	}
}

func TestProcessRoundTrip(t *testing.T) {
	p := &Process{Arm: "mk", Prompt: []int{1, 2}, Warm: []Run{{Emissions: ms(10, 20.5), Tokens: []int{3, 4}}}}
	var buf bytes.Buffer
	if err := WriteProcess(&buf, p); err != nil {
		t.Fatal(err)
	}
	got, err := ReadProcess(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if got.Arm != "mk" || got.TPOT() != p.TPOT() || len(got.Prompt) != 2 {
		t.Errorf("round trip = %+v, want %+v", got, p)
	}
	if _, err := ReadProcess(strings.NewReader(`{"arm":"mk","warm":[]}`)); err == nil {
		t.Error("ReadProcess with no warm runs = nil error")
	}
	if _, err := ReadProcess(strings.NewReader(`{"arm":"mk","extra":1}`)); err == nil {
		t.Error("ReadProcess with an unknown field = nil error")
	}
}
