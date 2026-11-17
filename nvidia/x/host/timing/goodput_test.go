package timing

import (
	"encoding/json"
	"errors"
	"slices"
	"testing"
	"time"
)

var testSLO = SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}

// server returns a measurement of a server whose p99s meet testSLO at
// rates up to threshold and miss it above.
func server(threshold float64, n int) func(rate float64, run int) (GoodputOutcome, error) {
	return func(rate float64, run int) (GoodputOutcome, error) {
		o := GoodputOutcome{Requests: n, TTFTP99: 500 * time.Millisecond, ITLP99: 10 * time.Millisecond}
		if rate > threshold {
			o.ITLP99 = 20 * time.Millisecond
		}
		return o, nil
	}
}

func testLadder() Ladder {
	return Ladder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2, Requests: 64, SLO: testSLO}
}

func TestSLOMet(t *testing.T) {
	ok := GoodputOutcome{Requests: 10, TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	tests := []struct {
		name string
		o    GoodputOutcome
		want bool
	}{
		{"at both targets", ok, true},
		{"ttft over", GoodputOutcome{Requests: 10, TTFTP99: time.Second + 1, ITLP99: ok.ITLP99}, false},
		{"itl over", GoodputOutcome{Requests: 10, TTFTP99: ok.TTFTP99, ITLP99: ok.ITLP99 + 1}, false},
		{"a failure", GoodputOutcome{Requests: 10, Failed: 1, TTFTP99: ok.TTFTP99, ITLP99: ok.ITLP99}, false},
		{"no requests", GoodputOutcome{}, false},
	}
	for _, tt := range tests {
		if got := testSLO.Met(tt.o); got != tt.want {
			t.Errorf("%s: Met(%+v) = %v, want %v", tt.name, tt.o, got, tt.want)
		}
	}
}

func TestMillisRoundsUp(t *testing.T) {
	tests := []struct {
		ms   float64
		want time.Duration
	}{
		{15, 15 * time.Millisecond},
		{15.0000001, 15*time.Millisecond + 1},
		{0.0000004, 1},
		{0, 0},
	}
	for _, tt := range tests {
		if got := Millis(tt.ms); got != tt.want {
			t.Errorf("Millis(%g) = %v, want %v", tt.ms, got, tt.want)
		}
	}
}

func TestLadderBisection(t *testing.T) {
	l := testLadder()
	tests := []struct {
		name      string
		threshold float64 // rates at or below pass
		saturated bool
	}{
		{"none pass", 0.5, false},
		{"low", 3.7, false},
		{"mid", 7.3, false},
		{"just below hi", 19.5, false},
		{"all pass", 50, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := l.Search(server(tt.threshold, l.Requests))
			if err != nil {
				t.Fatal(err)
			}
			if res.Saturated != tt.saturated {
				t.Errorf("saturated = %v, want %v", res.Saturated, tt.saturated)
			}
			want := min(tt.threshold, l.Hi)
			if tt.threshold < l.Lo {
				want = 0
			}
			if res.Goodput > want || res.Goodput < want*(1-l.Tol) {
				t.Errorf("goodput %.3f, want within %.0f%% below %.3f", res.Goodput, 100*l.Tol, want)
			}
			for _, tr := range res.Trials {
				if tr.Passed() && len(tr.Runs) != l.Runs {
					t.Errorf("rate %.3f passed after %d runs, want %d", tr.Rate, len(tr.Runs), l.Runs)
				}
			}
		})
	}
}

// TestLadderNeedsEveryRun misses only the second run above 5 req/s: those
// rates must not count.
func TestLadderNeedsEveryRun(t *testing.T) {
	l := testLadder()
	pass, fail := server(1e9, l.Requests), server(0, l.Requests)
	res, err := l.Search(func(rate float64, run int) (GoodputOutcome, error) {
		if run == 0 || rate <= 5 {
			return pass(rate, run)
		}
		return fail(rate, run)
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Goodput > 5 || res.Goodput < 5*(1-l.Tol) {
		t.Errorf("goodput %.3f, want just below 5", res.Goodput)
	}
}

// TestLadderCountsFailedRequests fails one request above 5 req/s with
// p99s that meet the SLO: a failed request is a miss.
func TestLadderCountsFailedRequests(t *testing.T) {
	l := testLadder()
	pass := server(1e9, l.Requests)
	res, err := l.Search(func(rate float64, run int) (GoodputOutcome, error) {
		o, err := pass(rate, run)
		if rate > 5 {
			o.Failed = 1
		}
		return o, err
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Goodput > 5 || res.Goodput < 5*(1-l.Tol) {
		t.Errorf("goodput %.3f, want just below 5", res.Goodput)
	}
}

// TestLadderRequiresItsRequestCount returns a short run: the ladder must
// refuse it, since a short run's p99 is not the defined one.
func TestLadderRequiresItsRequestCount(t *testing.T) {
	l := testLadder()
	pass := server(1e9, l.Requests)
	_, err := l.Search(func(rate float64, run int) (GoodputOutcome, error) {
		o, err := pass(rate, run)
		if rate > 3 {
			o.Requests = l.Requests / 2
		}
		return o, err
	})
	if err == nil {
		t.Fatal("search accepted a run with half the defined requests")
	}
}

func TestLadderErrors(t *testing.T) {
	good := testLadder()
	for _, tt := range []struct {
		name string
		edit func(*Ladder)
	}{
		{"zero lo", func(l *Ladder) { l.Lo = 0 }},
		{"lo equals hi", func(l *Ladder) { l.Lo = l.Hi }},
		{"zero tolerance", func(l *Ladder) { l.Tol = 0 }},
		{"tolerance 1", func(l *Ladder) { l.Tol = 1 }},
		{"one run", func(l *Ladder) { l.Runs = 1 }},
		{"step 1", func(l *Ladder) { l.Step = 1 }},
		{"no requests", func(l *Ladder) { l.Requests = 0 }},
		{"no ttft target", func(l *Ladder) { l.SLO.TTFTP99 = 0 }},
		{"no itl target", func(l *Ladder) { l.SLO.ITLP99 = 0 }},
	} {
		l := good
		tt.edit(&l)
		called := false
		_, err := l.Search(func(float64, int) (GoodputOutcome, error) { called = true; return GoodputOutcome{}, nil })
		if err == nil || called {
			t.Errorf("%s: err = %v, measured = %v; want an error before measuring", tt.name, err, called)
		}
	}
	boom := errors.New("boom")
	if _, err := good.Search(func(float64, int) (GoodputOutcome, error) { return GoodputOutcome{}, boom }); !errors.Is(err, boom) {
		t.Errorf("err = %v, want boom", err)
	}
}

// TestLadderReportsNonMonotone passes at 1 and 2 req/s, fails at 4 and 8,
// and passes again at 16: the ladder must stop and say so, not bisect
// between 2 and 4 as if the failure at 4 bounded the answer.
func TestLadderReportsNonMonotone(t *testing.T) {
	l := testLadder()
	pass, fail := server(1e9, l.Requests), server(0, l.Requests)
	res, err := l.Search(func(rate float64, run int) (GoodputOutcome, error) {
		if rate <= 3 || rate == 16 {
			return pass(rate, run)
		}
		return fail(rate, run)
	})
	if !errors.Is(err, ErrNonMonotone) {
		t.Fatalf("err = %v, want ErrNonMonotone", err)
	}
	if !res.NonMonotone || res.Goodput != 2 {
		t.Errorf("non-monotone=%v goodput=%g, want true and the lower bound 2", res.NonMonotone, res.Goodput)
	}
	for _, tr := range res.Trials {
		if tr.Rate > 2 && tr.Rate < 4 {
			t.Errorf("bisected at %g req/s through a non-monotone scan", tr.Rate)
		}
	}
}

func TestLadderScan(t *testing.T) {
	tests := []struct {
		l    Ladder
		want []float64
	}{
		{Ladder{Lo: 1, Hi: 20}, []float64{1, 2, 4, 8, 16, 20}},
		{Ladder{Lo: 1, Hi: 16}, []float64{1, 2, 4, 8, 16}},
		{Ladder{Lo: 0.5, Hi: 4, Step: 4}, []float64{0.5, 2, 4}},
	}
	for _, tt := range tests {
		if got := tt.l.Scan(); !slices.Equal(got, tt.want) {
			t.Errorf("%+v.Scan() = %v, want %v", tt.l, got, tt.want)
		}
	}
}

// TestResultRecordsDefinition checks that a result carries its SLO,
// request count, runs per rate and each run's measured p99s, through JSON.
func TestResultRecordsDefinition(t *testing.T) {
	l := testLadder()
	res, err := l.Search(server(7.3, l.Requests))
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(res)
	if err != nil {
		t.Fatal(err)
	}
	var got GoodputResult
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if got.SLO != l.SLO || got.Requests != l.Requests || got.Runs != l.Runs {
		t.Errorf("header slo=%v requests=%d runs=%d, want %v %d %d", got.SLO, got.Requests, got.Runs, l.SLO, l.Requests, l.Runs)
	}
	if len(got.Trials) != len(res.Trials) || len(got.Trials) == 0 {
		t.Fatalf("%d trials after round trip, want %d", len(got.Trials), len(res.Trials))
	}
	first := got.Trials[0].Runs[0]
	if first.Requests != l.Requests || first.TTFTP99 != 500*time.Millisecond || first.ITLP99 != 10*time.Millisecond || !first.Met {
		t.Errorf("first run %+v, want the measured outcome and met", first)
	}
	var missed bool
	for _, tr := range got.Trials {
		for _, r := range tr.Runs {
			if !r.Met && r.ITLP99 == 20*time.Millisecond {
				missed = true
			}
		}
	}
	if !missed {
		t.Error("no trial records the missing run's p99")
	}
}

// TestLadderStopsAtTolerance checks the rates bisected after the scan:
// bisection stops as soon as the bracket's width is within Tol of its
// upper end, and not a step earlier or later.
func TestLadderStopsAtTolerance(t *testing.T) {
	tests := []struct {
		tol  float64
		want []float64
	}{
		{0.05, []float64{6, 7, 7.5, 7.25}}, // [7.25, 7.5]: 0.25 <= 0.375
		{0.13, []float64{6, 7}},            // [7, 8]: 1 <= 1.04, though 1 > 0.13*7
		{0.3, []float64{6}},                // [4, 8]: 4 > 2.4; [6, 8]: 2 <= 2.4
	}
	for _, tt := range tests {
		l := testLadder()
		l.Tol = tt.tol
		res, err := l.Search(server(7.3, l.Requests))
		if err != nil {
			t.Fatal(err)
		}
		var got []float64
		for _, tr := range res.Trials[len(l.Scan()):] {
			got = append(got, tr.Rate)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("tol %g: bisected %v, want %v", tt.tol, got, tt.want)
		}
	}
}
