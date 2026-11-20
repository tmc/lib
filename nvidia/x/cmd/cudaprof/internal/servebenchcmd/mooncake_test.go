package servebenchcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

const mooncakeRows = `{"timestamp": 0, "input_length": 1100, "output_length": 6, "hash_ids": [0, 1, 2]}
{"timestamp": 0, "input_length": 600, "output_length": 6, "hash_ids": [0, 7]}
{"timestamp": 200, "input_length": 1536, "output_length": 6, "hash_ids": [0, 1, 9]}
`

func TestMooncakeTrace(t *testing.T) {
	gets := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gets++
		if !strings.HasSuffix(r.URL.Path, "/toolagent_trace.jsonl") {
			http.NotFound(w, r)
			return
		}
		w.Write([]byte(mooncakeRows))
	}))
	defer srv.Close()
	oldBase, oldTraces := mooncakeBase, mooncakeTraces
	t.Cleanup(func() { mooncakeBase, mooncakeTraces = oldBase, oldTraces })
	sum := sha256.Sum256([]byte(mooncakeRows))
	mooncakeBase = srv.URL + "/"
	mooncakeTraces = map[string]struct{ path, sha256 string }{
		"toolagent": {"traces/toolagent_trace.jsonl", hex.EncodeToString(sum[:])},
		"tampered":  {"traces/toolagent_trace.jsonl", strings.Repeat("0", 64)},
	}
	dir := t.TempDir()
	path, err := mooncakeTrace("toolagent", dir)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != mooncakeRows {
		t.Errorf("downloaded %q", b)
	}
	// A second call uses the copy.
	if _, err := mooncakeTrace("toolagent", dir); err != nil || gets != 1 {
		t.Errorf("second call: %v, %d downloads", err, gets)
	}
	if _, err := mooncakeTrace("tampered", t.TempDir()); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Errorf("tampered download: %v", err)
	}
	if err := os.WriteFile(path, []byte("changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := mooncakeTrace("toolagent", dir); err == nil {
		t.Error("changed copy: no error")
	}
	if p, err := mooncakeTrace("x/y.jsonl", dir); err != nil || p != "x/y.jsonl" {
		t.Errorf("file name: %q, %v", p, err)
	}
	if _, err := mooncakeTrace("conversation-typo", dir); err == nil {
		t.Error("unknown name: no error")
	}
}

// TestTraceCmdMooncake replays a Mooncake trace against the mock server
// and checks the SLO and stall fields of summary.json.
func TestTraceCmdMooncake(t *testing.T) {
	srv := httptest.NewServer(newMockServer(&mockConfig{model: "mock", ttft: time.Millisecond, itl: 30 * time.Millisecond, chunk: 1, divergeAt: -1, cache: true}))
	defer srv.Close()
	trace := filepath.Join(t.TempDir(), "trace.jsonl")
	if err := os.WriteFile(trace, []byte(mooncakeRows), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name     string
		slo      []string
		attained int
	}{
		{"met", []string{"-slo-ttft", "1s", "-slo-itl", "200ms"}, 3},
		{"missed", []string{"-slo-ttft", "1s", "-slo-itl", "1ms"}, 0},
		{"none", nil, -1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := t.TempDir()
			var stdout, stderr bytes.Buffer
			args := append([]string{"-url", srv.URL, "-model", "mock", "-out", out, "-mooncake", trace, "-vocab", writeVocab(t),
				"-tokens-per-block", "8", "-prompt-offset", "0"}, tt.slo...)
			if err := traceCmd(args, &stdout, &stderr); err != nil {
				t.Fatalf("trace: %v\n%s", err, stderr.String())
			}
			var sum traceSummary
			data, err := os.ReadFile(filepath.Join(out, "summary.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(data, &sum); err != nil {
				t.Fatal(err)
			}
			if sum.Requests != 3 || sum.FailedRequests != 0 || sum.PromptMismatches != 0 {
				t.Errorf("requests %d failed %d prompt mismatches %d", sum.Requests, sum.FailedRequests, sum.PromptMismatches)
			}
			if sum.LongestStallMs < 25 || sum.LongestStallMs > 1000 {
				t.Errorf("longest stall %.1fms, want about 30ms", sum.LongestStallMs)
			}
			if tt.attained < 0 {
				if sum.SLO != nil {
					t.Errorf("SLO %+v without -slo flags", sum.SLO)
				}
				return
			}
			if sum.SLO == nil || sum.SLO.Requests != 3 || sum.SLO.Attained != tt.attained {
				t.Errorf("SLO %+v, want %d of 3 attained", sum.SLO, tt.attained)
			}
		})
	}
	var stdout, stderr bytes.Buffer
	if err := traceCmd([]string{"-url", srv.URL, "-model", "mock", "-out", t.TempDir(), "-mooncake", trace, "-slo-ttft", "1s"}, &stdout, &stderr); err == nil {
		t.Error("-slo-ttft without -slo-itl: no error")
	}
	if err := traceCmd([]string{"-url", srv.URL, "-model", "mock", "-out", t.TempDir(), "-mooncake", trace, "-synth", "dynamic"}, &stdout, &stderr); err == nil {
		t.Error("-mooncake with -synth: no error")
	}
}

func TestLatencySLO(t *testing.T) {
	t0 := time.Unix(100, 0)
	rec := func(ttft, perToken time.Duration, tokens int, gap time.Duration, warm bool) agenttrace.Record {
		first := t0.Add(ttft)
		return agenttrace.Record{Warmup: warm, Response: &agenttrace.Response{Start: t0, FirstToken: first,
			End: first.Add(perToken * time.Duration(tokens-1)), CompletionTokens: tokens, MaxTokenGap: gap}}
	}
	recs := []agenttrace.Record{
		rec(100*time.Millisecond, 10*time.Millisecond, 11, 40*time.Millisecond, false), // meets both
		rec(900*time.Millisecond, 10*time.Millisecond, 11, 15*time.Millisecond, false), // TTFT too slow
		rec(100*time.Millisecond, 30*time.Millisecond, 11, 90*time.Millisecond, false), // ITL too slow
		rec(100*time.Millisecond, 10*time.Millisecond, 1, 0, false),                    // one token: no ITL
		rec(5*time.Second, time.Second, 3, 9*time.Second, true),                        // warm-start: not counted
		{Err: os.ErrDeadlineExceeded},                                                  // failed: not attained
	}
	stall, s := latencySLO(recs, 500*time.Millisecond, 20*time.Millisecond)
	if stall != 90 {
		t.Errorf("longest stall %vms, want 90", stall)
	}
	if s == nil || s.Requests != 5 || s.Attained != 2 || s.Attainment != 0.4 {
		t.Errorf("SLO %+v, want 2 of 5", s)
	}
	if _, s := latencySLO(recs, 0, 0); s != nil {
		t.Errorf("no SLO: %+v", s)
	}
}
