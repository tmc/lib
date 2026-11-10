package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/changeadmission"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/spanschema"
)

// fakeAutotuneEngine models a serving step whose step time depends on the
// active candidate. Sessions return IKET-shaped span trees.
type fakeAutotuneEngine struct {
	stepNs    map[string]float64 // per-step time by candidate id; 1e6 if absent
	jitterPct float64            // deterministic per-session jitter amplitude
	checkErr  map[string]error
	parityErr map[string]error
	swapErr   map[string]error
	// outlier, if set, makes one session of that candidate take a tenth of
	// the time: a single timing that must not decide a swap.
	outlier string
	// slotBias, if nonzero, scales the middle two sessions of every block:
	// an instrument that favours the B slots, which the A/A control must catch.
	slotBias float64
	// split names a candidate that is 20% slower in its first five blocks
	// and 20% faster in the rest: a median win the sign test must reject.
	split string
	// extraStep names a candidate whose sessions run one more step.
	extraStep string

	sessions map[string]int
	parity   map[string]int
	swaps    []string
	calls    int
}

func (f *fakeAutotuneEngine) Check(c serveAutotuneCandidate) error { return f.checkErr[c.ID] }

func (f *fakeAutotuneEngine) Parity(_ context.Context, _, c serveAutotuneCandidate) error {
	if f.parity == nil {
		f.parity = map[string]int{}
	}
	f.parity[c.ID]++
	return f.parityErr[c.ID]
}

func (f *fakeAutotuneEngine) Swap(_ context.Context, c serveAutotuneCandidate) error {
	if err := f.swapErr[c.ID]; err != nil {
		return err
	}
	f.swaps = append(f.swaps, c.ID)
	return nil
}

func (f *fakeAutotuneEngine) Session(_ context.Context, c serveAutotuneCandidate) ([]cudaotlp.Span, error) {
	if f.sessions == nil {
		f.sessions = map[string]int{}
	}
	f.sessions[c.ID]++
	n := f.calls
	f.calls++
	step, ok := f.stepNs[c.ID]
	if !ok {
		step = 1e6
	}
	// A fixed pseudo-random jitter in [-1, 1): splitmix64 of the call index.
	z := uint64(n+1) * 0x9E3779B97F4A7C15
	z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
	z = (z ^ z>>27) * 0x94D049BB133111EB
	z ^= z >> 31
	j := float64(z%2000)/1000 - 1
	step *= 1 + j*f.jitterPct/100
	if c.ID == f.outlier && f.sessions[c.ID] == 3 {
		step /= 10
	}
	if c.ID == f.split {
		if block := (f.sessions[c.ID] - 1) / 2; block < 5 {
			step *= 1.2
		} else {
			step *= 0.8
		}
	}
	if f.slotBias != 0 && (n%4 == 1 || n%4 == 2) {
		step *= f.slotBias
	}
	steps := 4
	if c.ID == f.extraStep {
		steps++
	}
	return fakeAutotuneSession(fmt.Sprintf("s%d", n), uint64(n)*1e9, steps, uint64(step)), nil
}

// fakeAutotuneSession returns a capture span with steps decode steps of
// stepNs each, every step one attention kernel, separated by host gaps.
func fakeAutotuneSession(id string, start uint64, steps int, stepNs uint64) []cudaotlp.Span {
	sid := cudaotlp.DeterministicSpanID(id, "session")
	trace := cudaotlp.DeterministicTraceID(id)
	spans := []cudaotlp.Span{{TraceID: trace, SpanID: sid, Name: "llama_infer.session", Start: start, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindCapture}}}
	t := start
	for i := range steps {
		st := cudaotlp.DeterministicSpanID(id, "step", fmt.Sprint(i))
		spans = append(spans,
			cudaotlp.Span{TraceID: trace, SpanID: st, ParentID: sid, Name: fmt.Sprintf("step %d", i), Start: t, End: t + stepNs, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindStep}},
			cudaotlp.Span{TraceID: trace, SpanID: cudaotlp.DeterministicSpanID(id, "kernel", fmt.Sprint(i)), ParentID: st, Name: "ServeAttention4", Start: t, End: t + stepNs/2, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "kernel.op": "attention"}},
		)
		t += stepNs + 50_000 // the host gap the step sum excludes
	}
	spans[0].End = t
	return spans
}

func TestServeAutotuneGates(t *testing.T) {
	inc := serveAutotuneCandidate{ID: "splits-8", Splits: 8}
	fast := serveAutotuneCandidate{ID: "splits-4", Splits: 4}
	faster := serveAutotuneCandidate{ID: "splits-2", Splits: 2}
	slow := serveAutotuneCandidate{ID: "splits-1", Splits: 1}
	bad := serveAutotuneCandidate{ID: "mutant", Splits: 4, combineMutant: true}
	tests := []struct {
		name  string
		eng   *fakeAutotuneEngine
		cands []serveAutotuneCandidate
		// want maps candidate id to the gate it fails, "" when promoted.
		want      map[string]string
		champion  string
		noSession []string // candidates no session may time
	}{
		{
			name:     "faster promoted",
			eng:      &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.9e6}, jitterPct: 1},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: ""},
			champion: fast.ID,
		},
		{
			name:     "slow mutant rejected",
			eng:      &fakeAutotuneEngine{stepNs: map[string]float64{slow.ID: 1.3e6}, jitterPct: 1},
			cands:    []serveAutotuneCandidate{slow},
			want:     map[string]string{slow.ID: "abba"},
			champion: inc.ID,
		},
		{
			name:      "parity before timing",
			eng:       &fakeAutotuneEngine{stepNs: map[string]float64{bad.ID: 0.5e6}, parityErr: map[string]error{bad.ID: errors.New("token 3 differs")}},
			cands:     []serveAutotuneCandidate{bad},
			want:      map[string]string{bad.ID: "parity"},
			champion:  inc.ID,
			noSession: []string{bad.ID},
		},
		{
			name:      "static before parity",
			eng:       &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.5e6}, checkErr: map[string]error{fast.ID: errors.New("splits exceed capacity")}},
			cands:     []serveAutotuneCandidate{fast},
			want:      map[string]string{fast.ID: "static"},
			champion:  inc.ID,
			noSession: []string{fast.ID},
		},
		{
			name:     "single timing does not decide",
			eng:      &fakeAutotuneEngine{jitterPct: 1, outlier: fast.ID},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: "abba"},
			champion: inc.ID,
		},
		{
			name:     "sign test rejects a median win",
			eng:      &fakeAutotuneEngine{split: fast.ID},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: "abba"},
			champion: inc.ID,
		},
		{
			name:     "within noise",
			eng:      &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.999e6}, jitterPct: 3},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: "abba"},
			champion: inc.ID,
		},
		{
			name:     "different steps fail closed",
			eng:      &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.5e6}, extraStep: fast.ID},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: "abba"},
			champion: inc.ID,
		},
		{
			name:     "swap failure keeps incumbent",
			eng:      &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.9e6}, swapErr: map[string]error{fast.ID: errors.New("graph capture failed")}},
			cands:    []serveAutotuneCandidate{fast},
			want:     map[string]string{fast.ID: "swap"},
			champion: inc.ID,
		},
		{
			name: "later candidates challenge the new incumbent",
			eng: &fakeAutotuneEngine{stepNs: map[string]float64{
				fast.ID: 0.9e6, faster.ID: 0.8e6, slow.ID: 0.85e6, bad.ID: 0.1e6,
			}, jitterPct: 1, parityErr: map[string]error{bad.ID: errors.New("token 0 differs")}},
			cands:     []serveAutotuneCandidate{fast, bad, faster, slow},
			want:      map[string]string{fast.ID: "", bad.ID: "parity", faster.ID: "", slow.ID: "abba"},
			champion:  faster.ID,
			noSession: []string{bad.ID},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := runServeAutotune(context.Background(), tt.eng, inc, tt.cands, serveAutotuneOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Trials) != len(tt.cands) {
				t.Fatalf("%d trials, want %d", len(r.Trials), len(tt.cands))
			}
			var promoted []string
			for _, tr := range r.Trials {
				want, ok := tt.want[tr.Candidate.ID]
				if !ok || tr.Gate != want {
					t.Errorf("%s: gate %q (%v), want %q", tr.Candidate.ID, tr.Gate, tr.Err, want)
				}
				if tr.Promoted != (tr.Gate == "") {
					t.Errorf("%s: promoted %v with gate %q", tr.Candidate.ID, tr.Promoted, tr.Gate)
				}
				if tr.Promoted {
					promoted = append(promoted, tr.Candidate.ID)
				}
			}
			if r.Champion.ID != tt.champion {
				t.Errorf("champion %s, want %s", r.Champion.ID, tt.champion)
			}
			if strings.Join(tt.eng.swaps, ",") != strings.Join(promoted, ",") {
				t.Errorf("swapped %v, promoted %v", tt.eng.swaps, promoted)
			}
			for _, id := range tt.noSession {
				if n := tt.eng.sessions[id]; n != 0 {
					t.Errorf("%s: %d sessions timed after an earlier gate failed", id, n)
				}
			}
			if tt.name == "static before parity" && tt.eng.parity[fast.ID] != 0 {
				t.Errorf("parity ran after the static gate failed")
			}
			if tt.name == "later candidates challenge the new incumbent" {
				if p := r.Trials[2].Parent; p != fast.ID {
					t.Errorf("third candidate challenged %s, want %s", p, fast.ID)
				}
				if g := r.Trials[2].Generation; g != 3 {
					t.Errorf("third candidate generation %d, want 3", g)
				}
			}
		})
	}
}

func TestServeAutotuneControl(t *testing.T) {
	inc := serveAutotuneCandidate{ID: "inc"}
	fast := serveAutotuneCandidate{ID: "fast"}
	eng := &fakeAutotuneEngine{stepNs: map[string]float64{fast.ID: 0.5e6}, slotBias: 0.9}
	r, err := runServeAutotune(context.Background(), eng, inc, []serveAutotuneCandidate{fast}, serveAutotuneOptions{})
	if err == nil || !strings.Contains(err.Error(), "a/a control") {
		t.Fatalf("biased instrument: err = %v, want an a/a control failure", err)
	}
	if len(eng.swaps) != 0 || len(r.Trials) != 0 {
		t.Fatalf("biased instrument swapped %v after %d trials", eng.swaps, len(r.Trials))
	}

	if _, err := runServeAutotune(context.Background(), &fakeAutotuneEngine{}, inc, nil, serveAutotuneOptions{Blocks: 5}); err == nil {
		t.Fatal("5 blocks, which cannot reach p < 0.05: no error")
	}
	for _, cands := range [][]serveAutotuneCandidate{{{ID: ""}}, {fast, fast}, {inc}} {
		if _, err := runServeAutotune(context.Background(), &fakeAutotuneEngine{}, inc, cands, serveAutotuneOptions{}); err == nil {
			t.Errorf("candidates %v: no error", cands)
		}
	}
}

func TestServeAutotuneLineage(t *testing.T) {
	inc := serveAutotuneCandidate{ID: "splits-8", Splits: 8}
	cands := []serveAutotuneCandidate{
		{ID: "splits-4", Splits: 4},
		{ID: "mutant", Splits: 4, combineMutant: true},
		{ID: "splits-1", Splits: 1},
	}
	eng := &fakeAutotuneEngine{
		stepNs:    map[string]float64{"splits-4": 0.9e6, "splits-1": 1.2e6},
		jitterPct: 1,
		parityErr: map[string]error{"mutant": errors.New("token 0 differs")},
	}
	clock := time.Unix(1_800_000_000, 0)
	now := func() time.Time { clock = clock.Add(time.Second); return clock }
	r, err := runServeAutotune(context.Background(), eng, inc, cands, serveAutotuneOptions{Now: now})
	if err != nil {
		t.Fatal(err)
	}
	spans, err := r.lineage("test")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"splits-4": "promoted", "mutant": "rejected_parity", "splits-1": "rejected_abba"}
	if len(spans) != len(want) {
		t.Fatalf("%d lineage spans, want %d", len(spans), len(want))
	}
	for _, s := range spans {
		id, _ := s.Attrs["candidate_id"].(string)
		if s.Attrs["gate_status"] != want[id] {
			t.Errorf("%s: gate_status %v, want %s", id, s.Attrs["gate_status"], want[id])
		}
		if s.Attrs["promoted"] != (want[id] == "promoted") {
			t.Errorf("%s: promoted %v", id, s.Attrs["promoted"])
		}
		if s.ParentID != "" {
			t.Errorf("%s: parent span %s, want a root", id, s.ParentID)
		}
		for k := range s.Attrs {
			if !spanschema.Valid(k) {
				t.Errorf("%s: unregistered attribute %q", id, k)
			}
		}
		switch id {
		case "splits-4":
			if d, _ := s.Attrs["abba_delta_pct"].(float64); d >= 0 {
				t.Errorf("promoted candidate abba_delta_pct %v, want negative", d)
			}
			if s.Attrs["sign_wins_b"] != 12 || s.Attrs["statistically_significant"] != true {
				t.Errorf("promoted candidate attrs %v", s.Attrs)
			}
			if s.Attrs["parent_candidate_id"] != inc.ID {
				t.Errorf("parent_candidate_id %v, want %s", s.Attrs["parent_candidate_id"], inc.ID)
			}
		case "mutant":
			if _, ok := s.Attrs["pairs"]; ok {
				t.Errorf("parity-rejected candidate carries abba attrs %v", s.Attrs)
			}
			if !strings.Contains(fmt.Sprint(s.Attrs["error"]), "token 0") {
				t.Errorf("mutant error attr %v", s.Attrs["error"])
			}
		case "splits-1":
			if s.Attrs["parent_candidate_id"] != "splits-4" {
				t.Errorf("parent_candidate_id %v, want splits-4", s.Attrs["parent_candidate_id"])
			}
		}
		if s.End <= s.Start {
			t.Errorf("%s: span [%d, %d]", id, s.Start, s.End)
		}
	}
}

func TestServeAutotuneVerdict(t *testing.T) {
	promoted := serveAutotuneTrial{Candidate: serveAutotuneCandidate{ID: "b"}, Promoted: true}
	failed := serveAutotuneTrial{Candidate: serveAutotuneCandidate{ID: "c"}, Gate: serveAutotuneGateABBA}
	tests := []struct {
		name  string
		round *serveAutotuneRound
		want  changeadmission.Verdict
	}{
		{"no round", nil, changeadmission.Withheld},
		{"no trials", &serveAutotuneRound{Champion: serveAutotuneCandidate{ID: "a"}}, changeadmission.Withheld},
		{"none promoted", &serveAutotuneRound{Champion: serveAutotuneCandidate{ID: "a"}, Trials: []serveAutotuneTrial{failed, failed}}, changeadmission.Rejected},
		{"one promoted", &serveAutotuneRound{Champion: serveAutotuneCandidate{ID: "b"}, Trials: []serveAutotuneTrial{failed, promoted}}, changeadmission.Retained},
	}
	for _, tt := range tests {
		if got, why := tt.round.verdict(); got != tt.want || why == "" {
			t.Errorf("%s: verdict = %s %q, want %s with a reason", tt.name, got, why, tt.want)
		}
	}
}
