package llmbench

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"time"
)

// testPoint returns a point of n requests at concurrency c, each with a
// TTFT of 100ms and the given TPOT over 4 tokens. Prompt i is [i+1, i+2],
// shifted by skew to make a different prompt set.
func testPoint(arm string, c, n int, tpot time.Duration, skew int) *Point {
	p := &Point{Arm: arm, Concurrency: c, Effective: min(c, n)}
	for i := range n {
		ids := []int{i + 1 + skew, i + 2}
		r := Request{PromptSHA256: HashPrompt(ids), InputIDs: ids, Start: time.Duration(i) * time.Millisecond}
		for k := range 4 {
			r.Emissions = append(r.Emissions, 100*time.Millisecond+time.Duration(k)*tpot)
			r.Tokens = append(r.Tokens, 7+k)
		}
		p.Requests = append(p.Requests, r)
	}
	return p
}

func TestPointValidate(t *testing.T) {
	tests := []struct {
		name string
		edit func(*Point)
		err  string
	}{
		{"valid", func(*Point) {}, ""},
		{"no requests", func(p *Point) { p.Requests = nil }, "no requests"},
		{"effective above concurrency", func(p *Point) { p.Effective = 5 }, "effective concurrency 5, want 1 to 4"},
		{"effective zero", func(p *Point) { p.Effective = 0 }, "effective concurrency 0"},
		{"prompt hash of another prompt", func(p *Point) { p.Requests[1].InputIDs = []int{9, 9} }, "request 1: prompt hash does not match"},
		{"no input IDs", func(p *Point) { p.Requests[0].InputIDs = nil }, "no input IDs"},
		{"invalid run", func(p *Point) { p.Requests[2].Emissions = p.Requests[2].Emissions[:1] }, "request 2: run"},
		{"logprob count", func(p *Point) { p.Requests[0].Logprobs = []float64{-1} }, "1 logprobs for 4 tokens"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := testPoint("x", 4, 6, 10*time.Millisecond, 0)
			tt.edit(p)
			err := p.Validate()
			if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
				t.Errorf("Validate = %v, want %q", err, tt.err)
			}
		})
	}
}

func TestPointMetrics(t *testing.T) {
	p := testPoint("x", 2, 3, 10*time.Millisecond, 0)
	p.Requests[2].Emissions = []time.Duration{300 * time.Millisecond, 400 * time.Millisecond, 500 * time.Millisecond, 600 * time.Millisecond}
	if p.TTFT() != 100*time.Millisecond || p.TPOT() != 10*time.Millisecond {
		t.Errorf("TTFT %v TPOT %v, want medians 100ms 10ms", p.TTFT(), p.TPOT())
	}
	// An unvalidated point with no requests has no median; the metrics
	// say 0 rather than panic.
	empty := &Point{Concurrency: 1}
	if empty.TTFT() != 0 || empty.TPOT() != 0 {
		t.Errorf("empty point: TTFT %v TPOT %v, want 0 0", empty.TTFT(), empty.TPOT())
	}
}

// arms returns blocks ABBA blocks of baseline and candidate points, the
// candidate with TPOT scaled by speed.
func arms(blocks int, speed float64, edit func(i int, p *Point)) (a, b []*Point) {
	for i := range 2 * blocks {
		// Alternate the baseline a little so the interval has width.
		base := time.Duration(10000+100*(i%3)) * time.Microsecond
		pa := testPoint("a", 4, 8, base, 0)
		pb := testPoint("b", 4, 8, time.Duration(float64(base)/speed), 0)
		if edit != nil {
			edit(i, pb)
		}
		a, b = append(a, pa), append(b, pb)
	}
	return a, b
}

func TestComparePoints(t *testing.T) {
	// MinBlocks is the boundary: it is accepted, one fewer is refused
	// (TestComparePointsRefuses).
	a, b := arms(MinBlocks, 1.25, nil)
	r, err := ComparePoints(a, b, (*Point).TPOT)
	if err != nil {
		t.Fatal(err)
	}
	if r.Blocks != MinBlocks || r.Wins != MinBlocks || r.Ratio < 1.24 || r.Ratio > 1.26 || !r.Beats(0.05) {
		t.Errorf("result %+v, want %d wins at ratio 1.25 beating a 5%% floor", r, MinBlocks)
	}
	a, b = arms(6, 1, nil)
	aa, err := ComparePoints(a, b, (*Point).TPOT)
	if err != nil {
		t.Fatal(err)
	}
	f, err := Floor(aa)
	if err != nil || f > 0.05 || aa.Beats(f) {
		t.Errorf("A/A floor %v, %v; result %+v", f, err, aa)
	}
}

func TestComparePointsRefuses(t *testing.T) {
	tests := []struct {
		name   string
		blocks int
		edit   func(i int, p *Point)
		trim   bool // drop one candidate point
		err    string
	}{
		{"MinBlocks-1 blocks", MinBlocks - 1, nil, false, fmt.Sprintf("need at least %d", MinBlocks)},
		{"one block", 1, nil, false, fmt.Sprintf("need at least %d", MinBlocks)},
		{"unequal counts", MinBlocks, nil, true, fmt.Sprintf("%d baseline and %d candidate", 2*MinBlocks, 2*MinBlocks-1)},
		{"different prompt set", 6, func(i int, p *Point) {
			if i == 3 {
				*p = *testPoint("b", 4, 8, 10*time.Millisecond, 1)
			}
		}, false, "point 15: prompt set differs"},
		{"reordered prompts", 6, func(i int, p *Point) {
			if i == 0 {
				p.Requests[0], p.Requests[1] = p.Requests[1], p.Requests[0]
			}
		}, false, "point 12: prompt set differs"},
		{"different concurrency", 6, func(i int, p *Point) {
			if i == 9 {
				p.Concurrency = 8
			}
		}, false, "point 21: concurrency 8"},
		{"invalid point", 6, func(i int, p *Point) {
			if i == 2 {
				p.Requests[0].PromptSHA256 = HashPrompt([]int{1})
			}
		}, false, "point 14: point: request 0: prompt hash"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, b := arms(tt.blocks, 1.1, tt.edit)
			if tt.trim {
				b = b[:len(b)-1]
			}
			_, err := ComparePoints(a, b, (*Point).TPOT)
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("ComparePoints = %v, want %q", err, tt.err)
			}
		})
	}
}

func TestPointsRoundTrip(t *testing.T) {
	ps := []*Point{testPoint("sglang", 1, 2, 10*time.Millisecond, 0), testPoint("sglang", 4, 8, 12*time.Millisecond, 0)}
	ps[0].Requests[0].Logprobs = []float64{-0.1, -0.2, -0.3, -0.4}
	var buf bytes.Buffer
	if err := WritePoints(&buf, ps); err != nil {
		t.Fatal(err)
	}
	got, err := ReadPoints(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[1].TPOT() != 12*time.Millisecond || got[0].Requests[0].Logprobs[3] != -0.4 || got[0].PromptSet() != ps[0].PromptSet() {
		t.Errorf("round trip = %+v", got)
	}
	for _, bad := range []string{`[]`, `[{"arm":"x","concurrency":1,"effective_concurrency":1,"requests":[]}]`, `[{"extra":1}]`} {
		if _, err := ReadPoints(strings.NewReader(bad)); err == nil {
			t.Errorf("ReadPoints(%s) = nil error", bad)
		}
	}
}

// ExampleComparePoints compares two arms over 6 ABBA blocks of one load
// point, the candidate decoding 20% faster.
func ExampleComparePoints() {
	var a, b []*Point
	for i := range 12 {
		tpot := time.Duration(10000+50*i) * time.Microsecond
		a = append(a, testPoint("sglang", 16, 32, tpot, 0))
		b = append(b, testPoint("mk", 16, 32, time.Duration(float64(tpot)/1.2), 0))
	}
	r, err := ComparePoints(a, b, (*Point).TPOT)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("ratio %.2f, %d of %d blocks won\n", r.Ratio, r.Wins, r.Blocks)
	// Output: ratio 1.20, 6 of 6 blocks won
}
