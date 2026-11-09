package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// TestServerRefusesSampling checks that /generate and /v1/completions
// answer 400 to a request asking for sampling, which BatchEngine would
// otherwise decode greedily, and serve requests that are greedy.
func TestServerRefusesSampling(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	cfg := DefaultBatchEngineConfig(topo)
	cfg.MaxBatchSize = 2
	cfg.CoalesceWindow = time.Millisecond
	cfg.StepDelay = 0
	engine, err := NewBatchEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := engine.Close(); err != nil {
			t.Error(err)
		}
	}()
	ts := httptest.NewServer(NewServer(engine))
	defer ts.Close()

	const prompt = `"prompt_tokens": [1, 2, 3], "max_new_tokens": 2`
	tests := []struct {
		name   string
		fields string
		want   int
	}{
		{"absent", ``, http.StatusOK},
		{"temperature 0", `, "temperature": 0`, http.StatusOK},
		{"no-op filters", `, "top_p": 1, "top_k": 1, "min_p": 0`, http.StatusOK},
		{"top_k off", `, "top_k": -1`, http.StatusOK},
		{"temperature", `, "temperature": 0.7`, http.StatusBadRequest},
		{"top_p", `, "top_p": 0.9`, http.StatusBadRequest},
		{"top_k", `, "top_k": 40`, http.StatusBadRequest},
		{"min_p", `, "min_p": 0.05`, http.StatusBadRequest},
		{"stream temperature", `, "temperature": 1, "stream": true`, http.StatusBadRequest},
	}
	for _, path := range []string{"/generate", "/v1/completions"} {
		for _, tt := range tests {
			t.Run(path+"/"+tt.name, func(t *testing.T) {
				resp, err := http.Post(ts.URL+path, "application/json", strings.NewReader(`{`+prompt+tt.fields+`}`))
				if err != nil {
					t.Fatal(err)
				}
				body, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				if resp.StatusCode != tt.want {
					t.Fatalf("status %d (%s), want %d", resp.StatusCode, strings.TrimSpace(string(body)), tt.want)
				}
				if tt.want == http.StatusBadRequest && !strings.Contains(string(body), "greedily only") {
					t.Fatalf("body %q does not say the server decodes greedily only", body)
				}
			})
		}
	}

	// Submit is the backstop for callers that bypass the handler.
	if _, err := engine.Submit(context.Background(), GenerateRequest{PromptTokens: []int32{1, 2, 3}, MaxNewTokens: 1, Temperature: 0.5}); err == nil {
		t.Fatal("Submit with temperature 0.5 succeeded")
	}
}
