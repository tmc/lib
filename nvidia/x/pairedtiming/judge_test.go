package pairedtiming

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

// steady returns n blocks with A at a and B at b, with a small jitter so
// the deltas are not all equal.
func steady(n int, a, b float64) []Block {
	out := make([]Block, n)
	for i := range out {
		j := 1 + 0.001*float64(i%3)
		out[i] = Block{A1: a * j, B1: b * j, B2: b, A2: a}
	}
	return out
}

// noise returns n A/A blocks whose deltas alternate between +eps and -eps.
func noise(n int, a, eps float64) []Block {
	out := make([]Block, n)
	for i := range out {
		s := eps
		if i%2 == 1 {
			s = -eps
		}
		out[i] = Block{A1: a, B1: a * (1 + s), B2: a * (1 + s), A2: a}
	}
	return out
}

func flat(n int, a, b float64) []Block {
	return slices.Repeat([]Block{{A1: a, B1: b, B2: b, A2: a}}, n)
}

func TestJudge(t *testing.T) {
	tests := []struct {
		name   string
		ab, aa []Block
		want   Outcome
		reason string
	}{
		{"faster beyond floor", steady(20, 10, 5), noise(20, 10, 0.01), Faster, ""},
		{"slower beyond floor", steady(20, 10, 12), noise(20, 10, 0.01), Slower, ""},
		{"faster within floor", steady(20, 10, 9.5), noise(20, 10, 0.06), NoClaim, "A/A floor"},
		// -2/10 and ±2/10 are the same float: a delta exactly at the floor.
		{"at the floor", flat(20, 10, 8), slices.Concat(flat(10, 10, 12), flat(10, 10, 8)), NoClaim, "A/A floor"},
		{"too few blocks", steady(5, 10, 5), noise(5, 10, 0.01), NoClaim, "sign test"},
		{"no difference", flat(20, 10, 10), flat(20, 10, 10), NoClaim, "A/A floor"},
		// The floor is a magnitude: A/A deltas of -10% bound a -5% effect.
		{"one-sided A/A noise", steady(20, 10, 9.5), flat(20, 10, 9), NoClaim, "A/A floor"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v, err := Judge(tt.ab, tt.aa, 0.05)
			if err != nil {
				t.Fatal(err)
			}
			if v.Outcome != tt.want || !strings.Contains(v.Reason, tt.reason) || (tt.want != NoClaim) != (v.Reason == "") {
				t.Errorf("outcome %v (%q), want %v (%q)\n%+v", v.Outcome, v.Reason, tt.want, tt.reason, v)
			}
		})
	}

	v, err := Judge(steady(20, 10, 5), noise(19, 10, 0.01), 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if v.Wins != 20 || v.Losses != 0 || v.P >= 1e-5 || v.Blocks != 20 || v.AA != 19 {
		t.Errorf("wins=%d losses=%d p=%g blocks=%d aa=%d, want 20, 0, < 1e-5, 20, 19", v.Wins, v.Losses, v.P, v.Blocks, v.AA)
	}
	if math.Abs(v.Delta+0.5) > 0.01 || math.Abs(v.Floor-0.01) > 1e-9 || math.Abs(v.AADelta) > 0.011 || v.MedianA < 10 || v.MedianB < 5 || v.MedianB > 5.01 {
		t.Errorf("unexpected verdict %+v", v)
	}
	// A stricter alpha turns the same data into no claim.
	if v, _ := Judge(steady(8, 10, 5), noise(8, 10, 0.01), 0.001); v.Outcome != NoClaim {
		t.Errorf("8 wins at alpha 0.001: %v, want NO_CLAIM", v.Outcome)
	}
}

func TestJudgeErrors(t *testing.T) {
	good := noise(4, 1, 0.01)
	tests := []struct {
		name   string
		ab, aa []Block
		alpha  float64
	}{
		{"no A/B blocks", nil, good, 0.05},
		{"no A/A blocks", good, nil, 0.05},
		{"zero sample", []Block{{A1: 0, B1: 1, B2: 1, A2: 1}}, good, 0.05},
		{"NaN sample", []Block{{A1: 1, B1: math.NaN(), B2: 1, A2: 1}}, good, 0.05},
		{"Inf sample", []Block{{A1: 1, B1: math.Inf(1), B2: 1, A2: 1}}, good, 0.05},
		{"bad A/A sample", good, []Block{{A1: 1, B1: 1, B2: -1, A2: 1}}, 0.05},
		{"alpha zero", good, good, 0},
		{"alpha one", good, good, 1},
	}
	for _, tt := range tests {
		if _, err := Judge(tt.ab, tt.aa, tt.alpha); err == nil {
			t.Errorf("%s: Judge succeeded, want error", tt.name)
		}
	}
}

// TestBlockDelta checks that drift within a block cancels: A averages 10.
func TestBlockDelta(t *testing.T) {
	if d := (Block{A1: 9, B1: 4, B2: 6, A2: 11}).delta(); d != -0.5 {
		t.Errorf("delta = %v, want -0.5", d)
	}
}

func TestDecide(t *testing.T) {
	tests := []struct {
		effect, floor, p float64
		want             Outcome
	}{
		{-0.2, 0.1, 0.01, Faster},
		{0.2, 0.1, 0.01, Slower},
		{0.1, 0.1, 0.01, NoClaim},
		{-0.1, 0.1, 0.01, NoClaim},
		{0.2, 0.1, 0.05, NoClaim},
		{0.2, math.NaN(), 0.01, NoClaim},
		{0.2, 0.1, math.NaN(), NoClaim},
		{0.2, 0, 0.049, Slower},
	}
	for _, tt := range tests {
		if got, _ := Decide(tt.effect, tt.floor, tt.p, 0.05); got != tt.want {
			t.Errorf("Decide(%v, %v, %v) = %v, want %v", tt.effect, tt.floor, tt.p, got, tt.want)
		}
	}
}

func TestCheckResolution(t *testing.T) {
	v := Verdict{Delta: -0.01, MedianA: 100} // an effect of 1
	if err := v.CheckResolution(0); err != nil {
		t.Errorf("tick 0: %v", err)
	}
	if err := v.CheckResolution(1); err != nil {
		t.Errorf("effect equal to the tick: %v", err)
	}
	if err := v.CheckResolution(1.5); !errors.Is(err, ErrBelowResolution) {
		t.Errorf("effect below the tick: err = %v, want ErrBelowResolution", err)
	}
}

func TestOutcomeText(t *testing.T) {
	b, err := json.Marshal(Verdict{Outcome: Faster})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"outcome":"FASTER"`) {
		t.Errorf("verdict JSON %s lacks the outcome name", b)
	}
	if _, err := json.Marshal(Outcome(7)); err == nil {
		t.Error("unknown outcome marshalled")
	}
}

// script is an Arm that returns its times in order and logs its name.
type script struct {
	name  string
	times []float64
	log   *[]string
	err   error
}

func (s *script) Time(ctx context.Context) (float64, error) {
	*s.log = append(*s.log, s.name)
	if s.err != nil {
		return 0, s.err
	}
	t := s.times[0]
	s.times = append(s.times[1:], t)
	return t, nil
}

func TestRunSchedule(t *testing.T) {
	var log []string
	a := &script{name: "a", times: []float64{10}, log: &log}
	b := &script{name: "b", times: []float64{5}, log: &log}
	r, err := Run(context.Background(), a, b, Plan{Pairs: 2, AA: 3})
	if err != nil {
		t.Fatal(err)
	}
	// Round 0: A/B then A/A; round 1: A/A then A/B; round 2: A/A only.
	want := strings.Fields("a b b a  a a a a  a a a a  a b b a  a a a a")
	if !slices.Equal(log, want) {
		t.Errorf("schedule\n got %v\nwant %v", log, want)
	}
	if len(r.AB) != 2 || len(r.AA) != 3 || r.AB[1] != (Block{10, 5, 5, 10}) || r.AA[0] != (Block{10, 10, 10, 10}) {
		t.Errorf("blocks AB=%v AA=%v", r.AB, r.AA)
	}
}

func TestRun(t *testing.T) {
	jitter := []float64{1, 1.01, 0.99, 1.02, 0.98, 1.005}
	scaled := func(k float64) []float64 {
		out := make([]float64, len(jitter))
		for i, j := range jitter {
			out[i] = k * j
		}
		return out
	}
	var log []string
	a := &script{name: "a", times: scaled(10), log: &log}
	b := &script{name: "b", times: scaled(5), log: &log}
	r, err := Run(context.Background(), a, b, Plan{Pairs: 20})
	if err != nil {
		t.Fatal(err)
	}
	if r.Outcome != Faster || len(r.AA) != 20 {
		t.Errorf("outcome %v with %d A/A blocks, want FASTER with 20\n%+v", r.Outcome, len(r.AA), r.Verdict)
	}

	// The same data with a tick above the effect: no claim.
	a.times, b.times = scaled(10), scaled(5)
	r, err = Run(context.Background(), a, b, Plan{Pairs: 20, Tick: 6})
	if !errors.Is(err, ErrBelowResolution) || r.Outcome != NoClaim || len(r.AB) != 20 {
		t.Errorf("tick 6: err=%v outcome=%v blocks=%d, want ErrBelowResolution, NO_CLAIM, 20", err, r.Outcome, len(r.AB))
	}

	// Alpha defaults to 0.05: 5 blocks cannot reach it.
	if r, err := Run(context.Background(), a, b, Plan{Pairs: 5}); err != nil || r.Outcome != NoClaim {
		t.Errorf("5 blocks: %v %v, want NO_CLAIM", r.Outcome, err)
	}
}

func TestRunErrors(t *testing.T) {
	var log []string
	a := &script{name: "a", times: []float64{1}, log: &log}
	boom := errors.New("boom")
	bad := &script{name: "b", log: &log, err: boom}
	if _, err := Run(context.Background(), a, bad, Plan{Pairs: 3}); !errors.Is(err, boom) {
		t.Errorf("arm error: %v, want boom", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Run(ctx, a, a, Plan{Pairs: 3}); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: %v", err)
	}
	log = nil
	for _, p := range []Plan{{}, {Pairs: -1}, {Pairs: 2, AA: -1}, {AA: 3}} {
		if _, err := Run(context.Background(), a, a, p); err == nil {
			t.Errorf("Run with %+v succeeded", p)
		}
	}
	if len(log) != 0 {
		t.Errorf("invalid plans ran %d samples, want none", len(log))
	}
}

func TestOneSidedSignTest(t *testing.T) {
	tests := []struct {
		wins, losses int
		want         float64
	}{
		{0, 0, 1},
		{0, 5, 1},
		{5, 0, 1.0 / 32},
		{3, 2, 0.5},                    // P(X >= 3 | n=5) = 16/32
		{4, 1, 6.0 / 32},               // C(5,4)+C(5,5)
		{10, 10, 616666.0 / (1 << 20)}, // P(X >= 10 | n=20)
		{20, 0, 1.0 / (1 << 20)},
	}
	for _, tt := range tests {
		if got := OneSidedSignTest(tt.wins, tt.losses); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("OneSidedSignTest(%d, %d) = %v, want %v", tt.wins, tt.losses, got, tt.want)
		}
	}
	// The one-sided p is half the two-sided one when wins dominate.
	if a, b := OneSidedSignTest(15, 5), SignTest(15, 5); math.Abs(2*a-b) > 1e-12 {
		t.Errorf("one-sided %v, two-sided %v: want a factor of 2", a, b)
	}
}
