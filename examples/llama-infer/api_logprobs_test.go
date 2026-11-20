//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// logprobBackend is a scriptBackend whose tokens carry a recorded
// log-probability, -0.5 - generated/10, at the token's position, as the
// serve loop attaches the step's records. drop leaves token drop (1-based)
// without one; wrong records it for another token.
type logprobBackend struct {
	scriptBackend
	drop, wrong int
}

func (b *logprobBackend) samples() bool { return true }

func (b *logprobBackend) attach(state *continuousbatch.State, r continuousbatch.Result) continuousbatch.Result {
	n := state.Generated + 1
	if n == b.drop {
		return r
	}
	p := logprob.Position{Pos: len(state.PromptTokenIDs) + state.Generated, Token: r.Token.ID}
	if n == b.wrong {
		p.Token++
	}
	p.SetLogProb(-0.5 - float64(state.Generated)/10)
	r.Token.LogProb = &p
	return r
}

func (b *logprobBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	rs := b.scriptBackend.PrefillBatch(requests)
	for i := range rs {
		rs[i] = b.attach(requests[i].State, rs[i])
	}
	return rs
}

func (b *logprobBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	rs := b.scriptBackend.DecodeBatch(ctx, states)
	for i := range rs {
		rs[i] = b.attach(states[i], rs[i])
	}
	return rs
}

func TestCompletionLogprobs(t *testing.T) {
	tests := []struct {
		name        string
		mode        string // the server's -serve-logprobs
		body        string
		drop, wrong int
		wantCode    int
		wantErr     string
	}{
		{name: "off", body: `{"prompt":"hi","max_tokens":3,"logprobs":1}`, wantCode: 400, wantErr: "logprobs is not supported"},
		{name: "raw", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1}`, wantCode: 200},
		{name: "chat bool", mode: "processed", body: `{"prompt":"hi","max_tokens":3,"logprobs":true,"temperature":0.7,"top_k":5,"seed":3}`, wantCode: 200},
		{name: "mode mismatch", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1,"logprobs_mode":"processed"}`, wantCode: 400, wantErr: "logprobs_mode"},
		{name: "stream", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1,"stream":true}`, wantCode: 400, wantErr: "stream"},
		{name: "top_logprobs", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1,"top_logprobs":2}`, wantCode: 400, wantErr: "top_logprobs"},
		{name: "bad value", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":"yes"}`, wantCode: 400, wantErr: "logprobs must be"},
		{name: "dropped", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1}`, drop: 2, wantCode: 500, wantErr: "recorded no logprob for completion token 1"},
		{name: "wrong token", mode: "raw", body: `{"prompt":"hi","max_tokens":3,"logprobs":1}`, wrong: 3, wantCode: 500, wantErr: "recorded for token"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			oldMode, oldRec := *serveLogprobMode, *serveLogprobRecord
			defer func() { *serveLogprobMode, *serveLogprobRecord = oldMode, oldRec }()
			*serveLogprobMode = tt.mode
			recPath := filepath.Join(t.TempDir(), "records.jsonl")
			*serveLogprobRecord = recPath
			serveLogprobRecords.mu.Lock()
			if serveLogprobRecords.file != nil {
				serveLogprobRecords.file.Close()
				serveLogprobRecords.file = nil
			}
			serveLogprobRecords.mu.Unlock()

			backend := &logprobBackend{scriptBackend: scriptBackend{text: "abc"}, drop: tt.drop, wrong: tt.wrong}
			srv := NewTelemetryServer(&ModelEngine{tokenizer: NewByteTokenizer()}, Config{Name: "test"})
			sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous, srv.continuousEngine = sched, backend
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(tt.body)))
			if w.Code != tt.wantCode {
				t.Fatalf("status %d, want %d: %s", w.Code, tt.wantCode, w.Body)
			}
			if tt.wantErr != "" {
				if !strings.Contains(w.Body.String(), tt.wantErr) {
					t.Fatalf("body %q, want %q", w.Body, tt.wantErr)
				}
				return
			}
			var resp CompletionResponse
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			lp := resp.Choices[0].Logprobs
			if lp == nil || len(lp.Content) != len(resp.TokenIDs) || len(lp.TokenLogprobs) != len(resp.TokenIDs) || string(lp.Mode) != tt.mode {
				t.Fatalf("logprobs %+v for tokens %v", lp, resp.TokenIDs)
			}
			for i, c := range lp.Content {
				want := -0.5 - float64(i)/10
				if c.TokenID != resp.TokenIDs[i] || c.Logprob == nil || *c.Logprob != want || math.Float64frombits(uint64(c.Bits)) != want {
					t.Errorf("token %d: %+v, want logprob %v", i, c, want)
				}
			}
			b, err := os.ReadFile(recPath)
			if err != nil {
				t.Fatal(err)
			}
			recs, err := logprob.ReadRecords(bytes.NewReader(b))
			if err != nil || len(recs) != 1 {
				t.Fatalf("records %d, err %v", len(recs), err)
			}
			r := recs[0]
			if r.Sequence.PromptLen+len(resp.TokenIDs) != len(r.Sequence.TokenIDs) || len(r.Pos) != len(resp.TokenIDs) || string(r.Mode) != tt.mode {
				t.Errorf("record %+v", r)
			}
			if strings.Contains(tt.body, "temperature") && (r.Sampling.Method != "sample" || r.Sampling.TopK != 5 || r.Sampling.Seed != 3) {
				t.Errorf("record sampling %+v", r.Sampling)
			}
		})
	}
}

// TestLogprobRecordRedaction runs the shared redaction vector (SLICE1
// §20.5) through a served completion: the written record must name
// neither the user, the host nor the IP in the environment, and a
// free-form string naming the user must stop the write.
func TestLogprobRecordRedaction(t *testing.T) {
	for k, v := range map[string]string{
		"HOME": "/home/someone", "USER": "someone",
		"LLAMA_MODEL":           "/home/someone/models/x.gguf",
		"CUDA_HOME":             "/home/someone/cuda-13.5",
		"GPU_LOCK_LABEL":        "someone@dgx-someone",
		"LLAMA_URL":             "http://someone:pw@10.1.2.3:8080/v1",
		"NSA_DIRECT_MAX_BLOCKS": "16",
	} {
		t.Setenv(k, v)
	}
	oldID := writeIdentity
	defer func() { writeIdentity = oldID }()
	writeIdentity = func() (string, string) { return "someone", "dgx-someone.example" }
	oldMode, oldRec := *serveLogprobMode, *serveLogprobRecord
	defer func() { *serveLogprobMode, *serveLogprobRecord = oldMode, oldRec }()
	*serveLogprobMode = "raw"

	serve := func(name string) (int, []byte) {
		recPath := filepath.Join(t.TempDir(), "records.jsonl")
		*serveLogprobRecord = recPath
		serveLogprobRecords.mu.Lock()
		if serveLogprobRecords.file != nil {
			serveLogprobRecords.file.Close()
			serveLogprobRecords.file = nil
		}
		serveLogprobRecords.mu.Unlock()
		backend := &logprobBackend{scriptBackend: scriptBackend{text: "abc"}}
		srv := NewTelemetryServer(&ModelEngine{tokenizer: NewByteTokenizer()}, Config{Name: name})
		sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
		if err != nil {
			t.Fatal(err)
		}
		defer sched.Close()
		srv.continuous, srv.continuousEngine = sched, backend
		w := httptest.NewRecorder()
		srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"prompt":"hi","max_tokens":3,"logprobs":1}`)))
		b, _ := os.ReadFile(recPath)
		return w.Code, b
	}
	code, b := serve("LLaMA-3.2-1B-Instruct")
	if code != 200 || len(b) == 0 {
		t.Fatalf("status %d, record %q", code, b)
	}
	for _, bad := range []string{"someone", "10.1.2.3"} {
		if bytes.Contains(b, []byte(bad)) {
			t.Errorf("record contains %q:\n%s", bad, b)
		}
	}
	if code, b := serve("x-someone-x"); code != 500 || len(b) != 0 {
		t.Errorf("model id naming the user: status %d, record %q; want 500 and no record", code, b)
	}
}
