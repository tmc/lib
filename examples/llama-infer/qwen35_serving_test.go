//go:build !tpu

package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/llama-infer/internal/qwen35"
)

type qwen35TestEngine struct{}

func (qwen35TestEngine) PrefillBatch(slots []int32, _ [][]int32) ([]int32, error) {
	out := make([]int32, len(slots))
	for i := range out {
		out[i] = 1
	}
	return out, nil
}

func (qwen35TestEngine) ForwardBatch(tokens, _, _ []int32, _ bool) ([]int32, [][]float32, error) {
	out := make([]int32, len(tokens))
	for i := range out {
		out[i] = 10
	}
	return out, nil, nil
}

func (qwen35TestEngine) Close() {}

func TestQwen35SharedServing(t *testing.T) {
	raw := []byte(`{"added_tokens":[{"id":10,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"H":0,"a":1,"i":2,"Hi":3},"merges":["H i"]}}`)
	tok, err := qwen35.ParseTokenizer(raw)
	if err != nil {
		t.Fatal(err)
	}
	tokenizer := qwen35Tokenizer{tok}
	backend := &modelFamilyBackend{engine: qwen35TestEngine{}, tokenizer: tokenizer, used: make([]bool, 1), maxSeq: 128}
	cfg := Config{Name: "qwen35", ServeSlots: 1, MaxSeqLen: 128}
	server, err := newModelFamilyServer(cfg, backend, tokenizer, qwen35ChatPrompt, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := server.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, tt := range []struct {
		path, method, body, want string
	}{
		{"/v1/completions", http.MethodPost, `{"prompt":"Hi","max_tokens":3,"temperature":0}`, `"text":"a"`},
		{"/v1/chat/completions", http.MethodPost, `{"messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"temperature":0}`, `"content":"a"`},
		{"/health", http.MethodGet, "", ""},
		{"/metrics", http.MethodGet, "", "llama_infer_generated_tokens_total "},
	} {
		res := httptest.NewRecorder()
		server.ServeHTTP(res, httptest.NewRequest(tt.method, tt.path, strings.NewReader(tt.body)))
		if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), tt.want) {
			t.Errorf("%s: status %d body %s, want status 200 containing %q", tt.path, res.Code, res.Body.String(), tt.want)
		}
	}
	// The same scheduler metrics are available to the dense engine.
	server.alternateTokenizer = nil
	res := httptest.NewRecorder()
	server.ServeHTTP(res, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "llama_infer_generated_tokens_total ") {
		t.Errorf("/metrics (dense scheduler): status %d body %s", res.Code, res.Body.String())
	}
}
