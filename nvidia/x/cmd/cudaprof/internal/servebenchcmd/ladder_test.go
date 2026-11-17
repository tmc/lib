package servebenchcmd

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// promptRecorder wraps a handler and records the prompt of every
// completion request it serves.
type promptRecorder struct {
	h       http.Handler
	mu      sync.Mutex
	prompts []string
}

func (p *promptRecorder) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.HasSuffix(r.URL.Path, "/v1/completions") {
		data, _ := io.ReadAll(r.Body)
		var body struct{ Prompt string }
		json.Unmarshal(data, &body)
		p.mu.Lock()
		p.prompts = append(p.prompts, body.Prompt)
		p.mu.Unlock()
		r.Body = io.NopCloser(bytes.NewReader(data))
	}
	p.h.ServeHTTP(w, r)
}

// runLadder runs servebench ladder against the fake server with the given
// spec and returns the record and the prompts the server saw.
func runLadder(t *testing.T, spec string, extra ...string) (*LadderRecord, []string, error) {
	t.Helper()
	rec := &promptRecorder{h: fakeServer()}
	srv := httptest.NewServer(rec)
	defer srv.Close()
	out := filepath.Join(t.TempDir(), "ladder.json")
	args := []string{"ladder", "-url", srv.URL + "/s/" + spec, "-model", "m",
		"-n", "4", "-prompt-len", "5", "-output-len", "3", "-seed", "7",
		"-lo", "20", "-hi", "40", "-runs", "2", "-tol", "0.1",
		"-slo-ttft-p99", "5s", "-slo-itl-p99", "5s", "-o", out}
	var stdout, stderr bytes.Buffer
	err := run(append(args, extra...), &stdout, &stderr)
	data, rerr := os.ReadFile(out)
	if rerr != nil {
		return nil, rec.prompts, err
	}
	var lr LadderRecord
	if err := json.Unmarshal(data, &lr); err != nil {
		t.Fatal(err)
	}
	return &lr, rec.prompts, err
}

// TestLadderFreshPrompts checks that every run of every rung sends its own
// prompts, none of them a prompt of servebench run, and that the record
// holds the definition and each run.
func TestLadderFreshPrompts(t *testing.T) {
	rec, prompts, err := runLadder(t, "ttft=2ms,itl=1ms")
	if err != nil {
		t.Fatal(err)
	}
	r := rec.Result
	if !r.Saturated || r.Goodput != 40 || r.Requests != 4 || r.Runs != 2 {
		t.Errorf("result saturated=%v goodput=%g requests=%d runs=%d, want true 40 4 2", r.Saturated, r.Goodput, r.Requests, r.Runs)
	}
	if len(rec.Runs) != 4 {
		t.Fatalf("%d runs recorded, want 2 rates x 2 runs", len(rec.Runs))
	}
	hashes := map[string]bool{}
	for _, run := range rec.Runs {
		hashes[run.PromptSet] = true
	}
	if len(hashes) != len(rec.Runs) {
		t.Errorf("%d distinct prompt sets over %d runs", len(hashes), len(rec.Runs))
	}
	if len(prompts) != 16 {
		t.Fatalf("server saw %d prompts, want 16", len(prompts))
	}
	pd, _ := parseDist("5")
	od, _ := parseDist("3")
	seen := map[string]bool{}
	for _, s := range syntheticSets(7, 0, 4, 4, 4, pd, od) {
		for _, p := range append(s.warm, s.measured...) {
			seen[p.Text] = true
		}
	}
	for _, p := range prompts {
		if seen[p] {
			t.Errorf("prompt %q sent twice, or also sent by servebench run", p)
		}
		seen[p] = true
	}
}

// TestLadderAppliesSLO serves a 20ms ITL against a 5ms ITL SLO: the
// lowest rung misses on its first run.
func TestLadderAppliesSLO(t *testing.T) {
	rec, _, err := runLadder(t, "ttft=2ms,itl=20ms", "-slo-itl-p99", "5ms")
	if err != nil {
		t.Fatal(err)
	}
	r := rec.Result
	if r.Goodput != 0 || r.Saturated {
		t.Errorf("goodput %g saturated %v, want 0 false", r.Goodput, r.Saturated)
	}
	first := r.Trials[0]
	if first.Rate != 20 || len(first.Runs) != 1 || first.Runs[0].Met {
		t.Fatalf("first trial %+v, want one missed run at 20 req/s", first)
	}
	if itl := first.Runs[0].ITLP99; itl < 15*time.Millisecond {
		t.Errorf("recorded itl p99 %v, want the served 20ms", itl)
	}
}

// TestLadderCountsFailures fails requests or stops them short: such a
// run misses even though its p99s meet the SLO.
func TestLadderCountsFailures(t *testing.T) {
	for _, spec := range []string{"ttft=2ms,itl=1ms,fail=3", "ttft=2ms,itl=1ms,short=1"} {
		rec, _, err := runLadder(t, spec)
		if err != nil {
			t.Fatalf("%s: %v", spec, err)
		}
		r := rec.Result
		if r.Goodput != 0 || r.Trials[0].Runs[0].Failed == 0 {
			t.Errorf("%s: goodput %g, first run %+v; want 0 and failures counted", spec, r.Goodput, r.Trials[0].Runs[0])
		}
	}
}

func TestLadderFlags(t *testing.T) {
	for _, args := range [][]string{
		{"-slo-itl-p99", "0"},
		{"-lo", "0"},
		{"-n", "0"},
		{"-runs", "1"},
	} {
		_, prompts, err := runLadder(t, "ttft=2ms,itl=1ms", args...)
		if err == nil || len(prompts) != 0 {
			t.Errorf("%v: err = %v after %d requests, want an error before sending", args, err, len(prompts))
		}
	}
}

// TestPointOutcomeEmptyVisible checks that the ladder counts a request
// with no visible output as not good, as run's goodput does, and that a
// point with no TTFT sample is invalid.
func TestPointOutcomeEmptyVisible(t *testing.T) {
	text := Request{MaxTokens: 2, TTFT: 0.001, E2E: 0.002, ITL: []float64{0.001}, Chunks: 2, StreamTokens: 2, UsageOutput: 2, UsagePrompt: 4, OutputTokens: 2}
	empty := Request{MaxTokens: 2, E2E: 0.002, UsageOutput: 2, UsagePrompt: 4, OutputTokens: 2, Outcome: outcomeEmptyVisible}
	failed := Request{MaxTokens: 2, UsageOutput: -1, UsagePrompt: -1, Error: "no generated text"}
	w := &Workload{IgnoreEOS: true}
	slo := timing.SLO{TTFTP99: time.Second, ITLP99: time.Second}
	tests := []struct {
		name       string
		reqs       []Request
		wantValid  bool
		wantFailed int
		wantMet    bool
		wantLine   string
	}{
		{"text", []Request{text, text}, true, 0, true, "ttft_n=2"},
		{"mixed", []Request{text, empty}, true, 1, false, "ttft_n=1"},
		{"all empty", []Request{empty, empty}, false, 2, false, "ttft_n=0"},
		{"failed and empty", []Request{failed, empty, text}, false, 2, false, "ttft_n=0"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &Point{Requests: tt.reqs}
			var invalid string
			p.Summary, invalid = summarize(tt.reqs, 1, w)
			p.Valid, p.Invalid = invalid == "", invalid
			if p.Valid != tt.wantValid {
				t.Fatalf("valid %v (%q), want %v", p.Valid, invalid, tt.wantValid)
			}
			if !p.Valid {
				p.Summary = nil
			}
			o := pointOutcome(p, w)
			if o.Requests != len(tt.reqs) || o.Failed != tt.wantFailed || slo.Met(o) != tt.wantMet {
				t.Errorf("outcome %+v met %v, want failed %d met %v", o, slo.Met(o), tt.wantFailed, tt.wantMet)
			}
			if line := outcomeLine(o, slo, p); !strings.Contains(line, " "+tt.wantLine+" ") {
				t.Errorf("line %q lacks %q", line, tt.wantLine)
			}
		})
	}
}
