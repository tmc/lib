package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestGPUSamplingErr(t *testing.T) {
	tests := []struct {
		name       string
		temp       float64
		jsonSchema string
		wantErr    string
	}{
		{name: "greedy"},
		{name: "negative temperature is greedy", temp: -1},
		{name: "temperature", temp: 0.7, wantErr: "-temp 0.7"},
		{name: "json schema", jsonSchema: `{"type":"string"}`, wantErr: "-json-schema"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := gpuSamplingErr(tt.temp, tt.jsonSchema)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v, want %q", err, tt.wantErr)
			}
		})
	}
}

// TestAfmoeServeRefusesSampling checks that the AFMoE server answers 400 to
// a request it would otherwise decode greedily against its parameters.
func TestAfmoeServeRefusesSampling(t *testing.T) {
	srv := NewAfmoeHTTPServer(AfmoeServerConfig{
		Engine:            NewAfmoeModelBatchEngine(4, 64, 32),
		PrefixCache:       NewAfmoeRadixPrefixCache(16, afmoeServeSlidingWindow),
		MaxBatchSize:      4,
		TargetConcurrency: 1,
		CoalesceWindow:    time.Millisecond,
		DefaultMaxTokens:  2,
	})
	t.Cleanup(func() {
		if err := srv.Close(); err != nil {
			t.Errorf("srv.Close: %v", err)
		}
	})
	tests := []struct {
		name, path, body string
		wantCode         int
	}{
		{"generate greedy", "/generate", `{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2}}`, 200},
		{"generate zero temperature with top_p", "/generate", `{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2,"temperature":0,"top_p":0.5}}`, 200},
		{"generate temperature", "/generate", `{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2,"temperature":0.8}}`, 400},
		{"generate top_p alone", "/generate", `{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2,"top_p":0.9}}`, 400},
		{"completions temperature", "/v1/completions", `{"prompt":[1,2,3],"max_tokens":2,"temperature":1}`, 400},
		{"completions top_k alone", "/v1/completions", `{"prompt":[1,2,3],"max_tokens":2,"top_k":5}`, 400},
		{"chat temperature", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.5}`, 400},
		{"chat greedy", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}`, 200},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body)))
			if w.Code != tt.wantCode {
				t.Fatalf("status %d, want %d: %s", w.Code, tt.wantCode, w.Body)
			}
			if tt.wantCode == 400 && !strings.Contains(w.Body.String(), "greedily only") && !strings.Contains(w.Body.String(), "need temperature") {
				t.Fatalf("body %q does not say why", w.Body)
			}
		})
	}
}
