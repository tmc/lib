//go:build !tpu

package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

func ptr[T any](v T) *T { return &v }

func TestRequestSampler(t *testing.T) {
	tests := []struct {
		name    string
		req     ChatCompletionRequest
		want    any
		wantErr string
	}{
		{name: "absent", want: nil},
		{name: "zero temperature", req: ChatCompletionRequest{Temperature: ptr[float32](0)}, want: nil},
		{name: "zero temperature ignores filters", req: ChatCompletionRequest{Temperature: ptr[float32](0), TopP: ptr[float32](0.5), TopK: ptr(4), MinP: ptr[float32](0.1)}, want: nil},
		{name: "no-op filters without temperature", req: ChatCompletionRequest{TopP: ptr[float32](1), TopK: ptr(-1), MinP: ptr[float32](0), Seed: ptr[int64](3)}, want: nil},
		{name: "top_p without temperature", req: ChatCompletionRequest{TopP: ptr[float32](0.9)}, wantErr: "need temperature > 0"},
		{name: "top_k without temperature", req: ChatCompletionRequest{TopK: ptr(20)}, wantErr: "need temperature > 0"},
		{name: "min_p without temperature", req: ChatCompletionRequest{MinP: ptr[float32](0.05)}, wantErr: "need temperature > 0"},
		{name: "negative temperature", req: ChatCompletionRequest{Temperature: ptr[float32](-1)}, wantErr: "temperature must be"},
		{name: "top_p zero", req: ChatCompletionRequest{Temperature: ptr[float32](1), TopP: ptr[float32](0)}, wantErr: "top_p must be"},
		{name: "top_p above one", req: ChatCompletionRequest{Temperature: ptr[float32](1), TopP: ptr[float32](1.5)}, wantErr: "top_p must be"},
		{name: "top_k below -1", req: ChatCompletionRequest{Temperature: ptr[float32](1), TopK: ptr(-2)}, wantErr: "top_k must be"},
		{name: "min_p above one", req: ChatCompletionRequest{Temperature: ptr[float32](1), MinP: ptr[float32](2)}, wantErr: "min_p must be"},
		{
			name: "sampled",
			req:  ChatCompletionRequest{Temperature: ptr[float32](0.7), TopP: ptr[float32](0.9), TopK: ptr(40), MinP: ptr[float32](0.05), Seed: ptr[int64](-1)},
			want: SamplerConfig{Method: "sample", Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, Seed: 1<<64 - 1},
		},
		{
			name: "top_k -1 disables",
			req:  ChatCompletionRequest{Temperature: ptr[float32](1), TopK: ptr(-1), Seed: ptr[int64](9)},
			want: SamplerConfig{Method: "sample", Temperature: 1, Seed: 9},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.req.sampler()
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestRequestSamplerDrawsSeed(t *testing.T) {
	req := ChatCompletionRequest{Temperature: ptr[float32](1)}
	a, err := req.sampler()
	if err != nil {
		t.Fatal(err)
	}
	b, err := req.sampler()
	if err != nil {
		t.Fatal(err)
	}
	if a.(SamplerConfig).Seed == b.(SamplerConfig).Seed {
		t.Fatalf("two unseeded requests drew the same seed %d", a.(SamplerConfig).Seed)
	}
}

// samplerBackend is a scriptBackend that records the sampler of each
// prefilled request and reports whether it samples.
type samplerBackend struct {
	scriptBackend
	sampling bool
	mu       sync.Mutex
	seen     []any
}

func (b *samplerBackend) samples() bool { return b.sampling }

func (b *samplerBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	b.mu.Lock()
	for _, r := range requests {
		b.seen = append(b.seen, r.State.Sampler)
	}
	b.mu.Unlock()
	return b.scriptBackend.PrefillBatch(requests)
}

// TestSamplingRefused checks that a request whose sampling parameters the
// serving path cannot honor gets 400 before any token is generated, rather
// than a greedy completion.
func TestSamplingRefused(t *testing.T) {
	tests := []struct {
		name       string
		sampling   bool
		continuous bool
		body       string
		wantCode   int
		wantErr    string
		wantSeen   []any
	}{
		{name: "greedy", continuous: true, body: `{"prompt":"p","max_tokens":2}`, wantCode: 200, wantSeen: []any{nil}},
		{name: "explicit zero", continuous: true, body: `{"prompt":"p","max_tokens":2,"temperature":0,"top_p":0.5}`, wantCode: 200, wantSeen: []any{nil}},
		{name: "temperature", continuous: true, body: `{"prompt":"p","max_tokens":2,"temperature":0.7}`, wantCode: 400, wantErr: "decodes greedily only"},
		{name: "temperature stream", continuous: true, body: `{"prompt":"p","max_tokens":2,"temperature":0.7,"stream":true}`, wantCode: 400, wantErr: "decodes greedily only"},
		{name: "top_p alone", continuous: true, body: `{"prompt":"p","max_tokens":2,"top_p":0.9}`, wantCode: 400, wantErr: "need temperature > 0"},
		{name: "engine path", body: `{"prompt":"p","max_tokens":2,"temperature":0.7}`, wantCode: 400, wantErr: "decodes greedily only"},
		{name: "no-op extras", continuous: true, body: `{"prompt":"p","max_tokens":2,"presence_penalty":0,"repetition_penalty":1,"n":1,"logprobs":false,"logit_bias":{}}`, wantCode: 200, wantSeen: []any{nil}},
		{name: "logit_bias", continuous: true, body: `{"prompt":"p","max_tokens":2,"logit_bias":{"5":-100}}`, wantCode: 400, wantErr: "logit_bias is not supported"},
		{name: "logprobs stream", continuous: true, body: `{"prompt":"p","max_tokens":2,"logprobs":3,"stream":true}`, wantCode: 400, wantErr: "logprobs is not supported"},
		{
			name: "sampling backend", sampling: true, continuous: true,
			body:     `{"prompt":"p","max_tokens":2,"temperature":0.7,"top_k":5,"seed":11}`,
			wantCode: 200,
			wantSeen: []any{SamplerConfig{Method: "sample", Temperature: 0.7, TopK: 5, Seed: 11}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := &samplerBackend{scriptBackend: scriptBackend{text: "ab"}, sampling: tt.sampling}
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			if tt.continuous {
				sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = sched.Close() })
				srv.continuous, srv.continuousEngine = sched, backend
			}
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(tt.body)))
			if w.Code != tt.wantCode {
				t.Fatalf("status %d, want %d: %s", w.Code, tt.wantCode, w.Body)
			}
			if tt.wantErr != "" && !strings.Contains(w.Body.String(), tt.wantErr) {
				t.Fatalf("body %q, want %q", w.Body, tt.wantErr)
			}
			backend.mu.Lock()
			defer backend.mu.Unlock()
			if !reflect.DeepEqual(backend.seen, tt.wantSeen) {
				t.Fatalf("backend saw samplers %#v, want %#v", backend.seen, tt.wantSeen)
			}
		})
	}
}

func TestCheckSamplerRemote(t *testing.T) {
	srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
	err := srv.checkSampler(SamplerConfig{Method: "sample", Temperature: 1}, ExecutionTarget{NodeID: "peer", Local: false})
	if err == nil || !strings.Contains(err.Error(), "not forwarded to remote nodes") {
		t.Fatalf("err = %v, want remote refusal", err)
	}
	if err := srv.checkSampler(nil, ExecutionTarget{NodeID: "peer"}); err != nil {
		t.Fatalf("greedy remote request refused: %v", err)
	}
}

func TestRequestUnsupported(t *testing.T) {
	tests := []struct {
		body string
		bad  string // "" if accepted
	}{
		{`{}`, ""},
		{`{"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1,"logit_bias":{},"n":1,"logprobs":null,"top_logprobs":0}`, ""},
		{`{"logprobs":false}`, ""},
		{`{"logprobs":0}`, ""},
		{`{"presence_penalty":0.5}`, "presence_penalty"},
		{`{"frequency_penalty":-1}`, "frequency_penalty"},
		{`{"repetition_penalty":1.1}`, "repetition_penalty"},
		{`{"repetition_penalty":0}`, "repetition_penalty"},
		{`{"logit_bias":{"42":5}}`, "logit_bias"},
		{`{"n":2}`, "n"},
		{`{"n":0}`, "n"},
		// logprobs itself is checked by checkLogprobs; see TestCompletionLogprobs.
		{`{"logprobs":true}`, ""},
		{`{"logprobs":5}`, ""},
		{`{"top_logprobs":2}`, "top_logprobs"},
	}
	for _, tt := range tests {
		t.Run(tt.body, func(t *testing.T) {
			var req ChatCompletionRequest
			if err := json.Unmarshal([]byte(tt.body), &req); err != nil {
				t.Fatal(err)
			}
			err := req.unsupported()
			switch {
			case tt.bad == "" && err != nil:
				t.Fatalf("unsupported() = %v, want nil", err)
			case tt.bad != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.bad+" ")):
				t.Fatalf("unsupported() = %v, want an error naming %s", err, tt.bad)
			}
		})
	}
}
