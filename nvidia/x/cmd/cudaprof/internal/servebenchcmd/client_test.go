package servebenchcmd

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDoStreamTokens(t *testing.T) {
	tests := []struct {
		name       string
		events     []string
		wantTokens int
		wantOutput int // usage output, or -1
	}{
		{"one per chunk", []string{
			`{"choices":[{"text":" a"}]}`,
			`{"choices":[{"text":" b"}]}`,
		}, 2, -1},
		{"final usage only", []string{
			`{"choices":[{"text":" a b"}]}`,
			`{"choices":[{"text":" c"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
		}, 2, 3},
		{"running usage", []string{
			`{"choices":[{"text":" a b"}],"usage":{"prompt_tokens":1,"completion_tokens":2}}`,
			`{"choices":[{"text":" c"}],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
			`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
		}, 3, 3},
		{"token step ids", []string{
			`{"choices":[{"text":" a b c"}],"token_step_ids":[1,1,2]}`,
			`{"choices":[{"text":" d"}],"step_id":3}`,
		}, 4, -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for _, e := range tt.events {
					fmt.Fprintf(w, "data: %s\n\n", e)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
			}))
			defer srv.Close()
			var r Request
			do(context.Background(), srv.Client(), srv.URL, []byte(`{}`), &r)
			if r.Error != "" {
				t.Fatal(r.Error)
			}
			if r.StreamTokens != tt.wantTokens || r.UsageOutput != tt.wantOutput {
				t.Errorf("stream tokens %d usage %d, want %d %d", r.StreamTokens, r.UsageOutput, tt.wantTokens, tt.wantOutput)
			}
			wantOut := tt.wantOutput
			if wantOut < 0 {
				wantOut = tt.wantTokens
			}
			if r.OutputTokens != wantOut {
				t.Errorf("output tokens %d, want %d", r.OutputTokens, wantOut)
			}
			if len(r.TokenArrivalUnixNs) != tt.wantTokens {
				t.Errorf("%d token arrivals, want %d", len(r.TokenArrivalUnixNs), tt.wantTokens)
			}
			var text strings.Builder
			for _, e := range tt.events {
				if i := strings.Index(e, `"text":"`); i >= 0 {
					rest := e[i+len(`"text":"`):]
					text.WriteString(rest[:strings.IndexByte(rest, '"')])
				}
			}
			sum := sha256.Sum256([]byte(text.String()))
			if want := hex.EncodeToString(sum[:]); r.OutputSHA256 != want {
				t.Errorf("output hash %s, want sha256(%q)", r.OutputSHA256, text.String())
			}
		})
	}
}

// TestDoEmptyVisibleOutput covers streams with no text: a server that
// decodes only special tokens (which it does not show, as with
// skip_special_tokens) still reports them in usage.
func TestDoEmptyVisibleOutput(t *testing.T) {
	finish := `{"choices":[{"text":"","finish_reason":"length"}]}`
	tests := []struct {
		name        string
		events      []string
		wantErr     string
		wantOutcome string
		wantTokens  int
		wantTTFT    bool
	}{
		{"text", []string{`{"choices":[{"text":" a"}]}`, finish,
			`{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}`}, "", "", 1, true},
		{"no text, usage", []string{finish,
			`{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":97}}`}, "", outcomeEmptyVisible, 97, false},
		{"no text, no usage", []string{finish}, "no generated text", "", 0, false},
		{"no text, zero usage", []string{finish,
			`{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":0}}`}, "no generated text", "", 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for _, e := range tt.events {
					fmt.Fprintf(w, "data: %s\n\n", e)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
			}))
			defer srv.Close()
			var r Request
			do(context.Background(), srv.Client(), srv.URL, []byte(`{}`), &r)
			if r.Error != tt.wantErr {
				t.Fatalf("error %q, want %q", r.Error, tt.wantErr)
			}
			if tt.wantErr != "" {
				return
			}
			if r.Outcome != tt.wantOutcome {
				t.Errorf("outcome %q, want %q", r.Outcome, tt.wantOutcome)
			}
			if r.OutputTokens != tt.wantTokens {
				t.Errorf("output tokens %d, want %d", r.OutputTokens, tt.wantTokens)
			}
			if (r.TTFT > 0) != tt.wantTTFT {
				t.Errorf("ttft %g, want positive: %v", r.TTFT, tt.wantTTFT)
			}
			if r.E2E <= 0 {
				t.Errorf("e2e %g, want positive", r.E2E)
			}
		})
	}
}

// TestSummarizeEmptyVisibleOutput checks that a request with no visible
// output counts as completed and in output tokens, but adds no TTFT, TPOT
// or ITL sample and does not count as good.
func TestSummarizeEmptyVisibleOutput(t *testing.T) {
	reqs := []Request{
		{MaxTokens: 2, TTFT: 0.1, E2E: 0.2, ITL: []float64{0.1}, Chunks: 2, StreamTokens: 2, UsageOutput: 2, UsagePrompt: 4, OutputTokens: 2},
		{MaxTokens: 2, E2E: 0.3, UsageOutput: 2, UsagePrompt: 4, OutputTokens: 2, Outcome: outcomeEmptyVisible},
	}
	s, invalid := summarize(reqs, 1, &Workload{IgnoreEOS: true, SLOTTFT: 1, SLOTPOT: 1})
	if invalid != "" {
		t.Fatal(invalid)
	}
	if s.Failed != 0 || s.EmptyVisible != 1 || s.OutputTokens != 4 || s.UsageMismatch != 0 {
		t.Errorf("failed %d empty %d output %d mismatch %d, want 0 1 4 0", s.Failed, s.EmptyVisible, s.OutputTokens, s.UsageMismatch)
	}
	if s.TTFT.N != 1 || s.TPOT.N != 1 || s.ITL.N != 1 || s.E2E.N != 2 {
		t.Errorf("samples ttft %d tpot %d itl %d e2e %d, want 1 1 1 2", s.TTFT.N, s.TPOT.N, s.ITL.N, s.E2E.N)
	}
	if s.GoodFrac != 0.5 {
		t.Errorf("good fraction %g, want 0.5", s.GoodFrac)
	}
}
