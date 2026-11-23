// SPDX-License-Identifier: Apache-2.0

package semcache_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/lm/semcache"
)

func vecCosine2D(target float64) []float32 {
	return []float32{float32(target), float32(math.Sqrt(1 - target*target))}
}

func makeCompletionJSON(id, model, content string) string {
	return fmt.Sprintf(`{"id":%q,"object":"chat.completion","created":1700000000,"model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}]}`, id, model, content)
}

func TestHTTPEmbedder(t *testing.T) {
	t.Run("success and endpoint normalization", func(t *testing.T) {
		var gotPath, gotAuth, gotModel, gotInput string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotPath = r.URL.Path
			gotAuth = r.Header.Get("Authorization")
			var req struct {
				Model string `json:"model"`
				Input string `json:"input"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			gotModel = req.Model
			gotInput = req.Input
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.6,0.8]}]}`)
		}))
		defer srv.Close()

		for _, ep := range []string{srv.URL, srv.URL + "/v1", srv.URL + "/v1/embeddings"} {
			emb, err := semcache.NewHTTPEmbedder(semcache.HTTPEmbedderConfig{
				Endpoint: ep,
				Model:    "text-embedding-3-small",
				APIKey:   "sk-test",
				Timeout:  5 * time.Second,
			})
			if err != nil {
				t.Fatalf("NewHTTPEmbedder(%q) error: %v", ep, err)
			}
			vec, err := emb.Embed(context.Background(), "hello world")
			if err != nil {
				t.Fatalf("Embed(%q) error: %v", ep, err)
			}
			if gotPath != "/v1/embeddings" {
				t.Fatalf("path = %q, want /v1/embeddings", gotPath)
			}
			if gotAuth != "Bearer sk-test" {
				t.Fatalf("Authorization = %q, want Bearer sk-test", gotAuth)
			}
			if gotModel != "text-embedding-3-small" || gotInput != "hello world" {
				t.Fatalf("payload model=%q input=%q", gotModel, gotInput)
			}
			if len(vec) != 2 || vec[0] != 0.6 || vec[1] != 0.8 {
				t.Fatalf("vec = %v, want [0.6 0.8]", vec)
			}
		}
	})

	t.Run("non-200 status", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "upstream overloaded", http.StatusServiceUnavailable)
		}))
		defer srv.Close()

		emb, err := semcache.NewHTTPEmbedder(semcache.HTTPEmbedderConfig{Endpoint: srv.URL, Model: "m"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := emb.Embed(context.Background(), "hi"); err == nil || !strings.Contains(err.Error(), "503") {
			t.Fatalf("Embed err = %v, want 503 error", err)
		}
	})

	t.Run("bounded response size", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(bytes.Repeat([]byte("a"), 512))
		}))
		defer srv.Close()

		emb, err := semcache.NewHTTPEmbedder(semcache.HTTPEmbedderConfig{
			Endpoint:         srv.URL,
			Model:            "m",
			MaxResponseBytes: 128,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := emb.Embed(context.Background(), "hi"); err == nil || !strings.Contains(err.Error(), "exceeds") {
			t.Fatalf("Embed err = %v, want size limit error", err)
		}
	})

	t.Run("empty embedding response", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.WriteString(w, `{"data":[]}`)
		}))
		defer srv.Close()

		emb, err := semcache.NewHTTPEmbedder(semcache.HTTPEmbedderConfig{Endpoint: srv.URL, Model: "m"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := emb.Embed(context.Background(), "hi"); !errors.Is(err, semcache.ErrEmptyVector) {
			t.Fatalf("Embed err = %v, want ErrEmptyVector", err)
		}
	})

	t.Run("config validation", func(t *testing.T) {
		bad := []semcache.HTTPEmbedderConfig{
			{Endpoint: ""},
			{Endpoint: "ftp://example.com"},
			{Endpoint: "http://example.com", Timeout: -time.Second},
			{Endpoint: "http://example.com", MaxResponseBytes: -1},
		}
		for _, cfg := range bad {
			if _, err := semcache.NewHTTPEmbedder(cfg); err == nil {
				t.Fatalf("NewHTTPEmbedder(%+v) succeeded, want error", cfg)
			}
		}
	})
}

func TestNewGatewayValidation(t *testing.T) {
	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
	if err != nil {
		t.Fatal(err)
	}
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {})
	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		return []float32{1, 0}, nil
	})

	if _, err := semcache.NewGateway(nil, embedder, cache, semcache.GatewayOptions{}); err == nil {
		t.Fatal("expected error for nil upstream")
	}
	if _, err := semcache.NewGateway(upstream, nil, cache, semcache.GatewayOptions{}); err == nil {
		t.Fatal("expected error for nil embedder")
	}
	if _, err := semcache.NewGateway(upstream, embedder, nil, semcache.GatewayOptions{}); err == nil {
		t.Fatal("expected error for nil cache")
	}
	if _, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{MaxCacheTemperature: -0.1}); err == nil {
		t.Fatal("expected error for negative MaxCacheTemperature")
	}
	if _, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{MaxCacheTemperature: math.NaN()}); err == nil {
		t.Fatal("expected error for NaN MaxCacheTemperature")
	}
	if _, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{MaxBodyBytes: -1}); err == nil {
		t.Fatal("expected error for negative MaxBodyBytes")
	}
}

func TestGatewaySemanticHitAndStreamingReplay(t *testing.T) {
	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 64})
	if err != nil {
		t.Fatal(err)
	}

	var upstreamCalls atomic.Int64
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, makeCompletionJSON("chatcmpl-1", "gpt-4o", "Paris is the capital of France."))
	})

	vecs := map[string][]float32{
		"What is the capital of France?":     {1, 0},
		"Tell me the capital city of France": vecCosine2D(0.992),
	}
	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		v, ok := vecs[text]
		if !ok {
			return nil, fmt.Errorf("unexpected prompt %q", text)
		}
		return v, nil
	})

	gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
	if err != nil {
		t.Fatal(err)
	}

	postChat := func(body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		gw.ServeHTTP(rec, req)
		return rec
	}

	// 1. First request misses and hits upstream once.
	rec1 := postChat(`{"model":"gpt-4o","messages":[{"role":"user","content":"What is the capital of France?"}]}`)
	if rec1.Code != http.StatusOK {
		t.Fatalf("req1 status = %d, want 200", rec1.Code)
	}
	if got := rec1.Header().Get("X-SemCache"); got != "MISS" {
		t.Fatalf("req1 X-SemCache = %q, want MISS", got)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls after req1 = %d, want 1", upstreamCalls.Load())
	}

	// 2. Near-identical prompt (cosine 0.992 > 0.98) hits cache with zero upstream call.
	rec2 := postChat(`{"model":"gpt-4o","messages":[{"role":"user","content":"Tell me the capital city of France"}]}`)
	if rec2.Code != http.StatusOK {
		t.Fatalf("req2 status = %d, want 200", rec2.Code)
	}
	if got := rec2.Header().Get("X-SemCache"); got != "HIT" {
		t.Fatalf("req2 X-SemCache = %q, want HIT", got)
	}
	simStr := rec2.Header().Get("X-SemCache-Similarity")
	simVal, err := strconv.ParseFloat(simStr, 64)
	if err != nil || math.Abs(simVal-0.992) > 1e-4 {
		t.Fatalf("req2 X-SemCache-Similarity = %q (parsed %v, err=%v), want ~0.992", simStr, simVal, err)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls after semantic HIT = %d, want 1", upstreamCalls.Load())
	}
	if rec2.Body.String() != rec1.Body.String() {
		t.Fatalf("cached body mismatch:\ngot:  %s\nwant: %s", rec2.Body.String(), rec1.Body.String())
	}

	// 3. Streaming request on semantic HIT replays valid OpenAI SSE ending in data: [DONE].
	rec3 := postChat(`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"Tell me the capital city of France"}]}`)
	if rec3.Code != http.StatusOK {
		t.Fatalf("stream hit status = %d, want 200", rec3.Code)
	}
	if got := rec3.Header().Get("X-SemCache"); got != "HIT" {
		t.Fatalf("stream hit X-SemCache = %q, want HIT", got)
	}
	if ct := rec3.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("stream hit Content-Type = %q, want text/event-stream", ct)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls after streaming HIT = %d, want 1", upstreamCalls.Load())
	}

	var events []string
	scanner := bufio.NewScanner(rec3.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data: ") {
			events = append(events, strings.TrimPrefix(line, "data: "))
		}
	}
	if len(events) < 2 {
		t.Fatalf("expected >= 2 SSE data events, got %d: %v", len(events), events)
	}
	if events[len(events)-1] != "[DONE]" {
		t.Fatalf("last SSE event = %q, want [DONE]", events[len(events)-1])
	}

	var contentBuf strings.Builder
	var sawStop bool
	for _, raw := range events[:len(events)-1] {
		var chunk struct {
			ID      string `json:"id"`
			Object  string `json:"object"`
			Model   string `json:"model"`
			Choices []struct {
				Index int `json:"index"`
				Delta struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(raw), &chunk); err != nil {
			t.Fatalf("invalid SSE JSON chunk %q: %v", raw, err)
		}
		if chunk.Object != "chat.completion.chunk" {
			t.Fatalf("chunk object = %q, want chat.completion.chunk", chunk.Object)
		}
		for _, ch := range chunk.Choices {
			contentBuf.WriteString(ch.Delta.Content)
			if ch.FinishReason != nil && *ch.FinishReason == "stop" {
				sawStop = true
			}
		}
	}
	if contentBuf.String() != "Paris is the capital of France." {
		t.Fatalf("reconstructed SSE content = %q", contentBuf.String())
	}
	if !sawStop {
		t.Fatal("SSE replay missing finish_reason=stop chunk")
	}

	stats := gw.Stats()
	if stats.Lookups != 3 || stats.Hits != 2 || stats.Misses != 1 || stats.Stores != 1 || stats.UpstreamSaved != 2 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
}

func TestGatewayStrictBoundaryAndScopeIsolation(t *testing.T) {
	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 64})
	if err != nil {
		t.Fatal(err)
	}

	var upstreamCalls atomic.Int64
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, makeCompletionJSON(fmt.Sprintf("id-%d", n), "gpt-4o", fmt.Sprintf("reply-%d", n)))
	})

	vecs := map[string][]float32{
		"seed":   {1, 0, 0, 0},
		"eq0980": {49, 9, 3, 3}, // exact 49/50 = 0.9800
		"lt0979": {0.9799, float32(math.Sqrt(1 - 0.9799*0.9799)), 0, 0},
		"gt0981": {0.9801, float32(math.Sqrt(1 - 0.9801*0.9801)), 0, 0},
	}
	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		return vecs[text], nil
	})

	gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
	if err != nil {
		t.Fatal(err)
	}

	send := func(model, sys, user string) *httptest.ResponseRecorder {
		var msgs []map[string]string
		if sys != "" {
			msgs = append(msgs, map[string]string{"role": "system", "content": sys})
		}
		msgs = append(msgs, map[string]string{"role": "user", "content": user})
		payload, _ := json.Marshal(map[string]any{"model": model, "messages": msgs})
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
		rec := httptest.NewRecorder()
		gw.ServeHTTP(rec, req)
		return rec
	}

	// Seed entry under model=gpt-4o, system="be concise".
	if rec := send("gpt-4o", "be concise", "seed"); rec.Header().Get("X-SemCache") != "MISS" {
		t.Fatalf("seed X-SemCache = %q, want MISS", rec.Header().Get("X-SemCache"))
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls = %d, want 1", upstreamCalls.Load())
	}

	// Cross-model isolation: identical prompt/vector under different model MUST MISS.
	if rec := send("gpt-4o-mini", "be concise", "seed"); rec.Header().Get("X-SemCache") != "MISS" {
		t.Fatalf("different model X-SemCache = %q, want MISS", rec.Header().Get("X-SemCache"))
	}
	if upstreamCalls.Load() != 2 {
		t.Fatalf("upstreamCalls = %d, want 2", upstreamCalls.Load())
	}

	// Cross-system-prompt isolation: identical prompt/vector under different system prompt MUST MISS.
	if rec := send("gpt-4o", "speak like a pirate", "seed"); rec.Header().Get("X-SemCache") != "MISS" {
		t.Fatalf("different system prompt X-SemCache = %q, want MISS", rec.Header().Get("X-SemCache"))
	}
	if upstreamCalls.Load() != 3 {
		t.Fatalf("upstreamCalls = %d, want 3", upstreamCalls.Load())
	}

	// Boundary checks in a fresh scope so stored boundary misses don't match each other.
	if rec := send("boundary-model", "sys", "seed"); rec.Header().Get("X-SemCache") != "MISS" {
		t.Fatalf("boundary seed = %q, want MISS", rec.Header().Get("X-SemCache"))
	}
	// Exact 0.9800 must MISS (do not store by returning non-200? No, use fresh scope per probe!).
	for _, tc := range []struct {
		name      string
		probe     string
		wantCache string
	}{
		{"exact 0.9800 misses", "eq0980", "MISS"},
		{"0.9799 misses", "lt0979", "MISS"},
		{"0.9801 hits", "gt0981", "HIT"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scopeModel := "probe-" + tc.probe
			_ = send(scopeModel, "sys", "seed")
			callsBefore := upstreamCalls.Load()
			rec := send(scopeModel, "sys", tc.probe)
			if got := rec.Header().Get("X-SemCache"); got != tc.wantCache {
				t.Fatalf("X-SemCache = %q, want %q", got, tc.wantCache)
			}
			if tc.wantCache == "HIT" && upstreamCalls.Load() != callsBefore {
				t.Fatalf("HIT unexpectedly called upstream")
			}
			if tc.wantCache == "MISS" && upstreamCalls.Load() != callsBefore+1 {
				t.Fatalf("MISS did not call upstream")
			}
		})
	}
}

func TestGatewayBypassConditions(t *testing.T) {
	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 32})
	if err != nil {
		t.Fatal(err)
	}

	var upstreamCalls atomic.Int64
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, makeCompletionJSON("id-1", "gpt-4o", "ok"))
	})

	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		return []float32{1, 0}, nil
	})

	gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{
		MaxCacheTemperature: 0.2,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Prime the cache with temperature 0.2 (allowed).
	primeReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4o","temperature":0.2,"messages":[{"role":"user","content":"hello"}]}`))
	primeRec := httptest.NewRecorder()
	gw.ServeHTTP(primeRec, primeReq)
	if primeRec.Header().Get("X-SemCache") != "MISS" {
		t.Fatalf("prime X-SemCache = %q, want MISS", primeRec.Header().Get("X-SemCache"))
	}

	// Verify temperature=0.2 hits before testing bypasses.
	hitReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4o","temperature":0.2,"messages":[{"role":"user","content":"hello"}]}`))
	hitRec := httptest.NewRecorder()
	gw.ServeHTTP(hitRec, hitReq)
	if hitRec.Header().Get("X-SemCache") != "HIT" {
		t.Fatalf("temp=0.2 X-SemCache = %q, want HIT", hitRec.Header().Get("X-SemCache"))
	}

	bypasses := []struct {
		name    string
		body    string
		headers map[string]string
	}{
		{
			name: "high temperature",
			body: `{"model":"gpt-4o","temperature":0.7,"messages":[{"role":"user","content":"hello"}]}`,
		},
		{
			name: "n greater than 1",
			body: `{"model":"gpt-4o","n":2,"messages":[{"role":"user","content":"hello"}]}`,
		},
		{
			name: "tools present",
			body: `{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"user","content":"hello"}]}`,
		},
		{
			name:    "Cache-Control no-cache",
			body:    `{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}`,
			headers: map[string]string{"Cache-Control": "no-cache"},
		},
		{
			name:    "Cache-Control no-store",
			body:    `{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}`,
			headers: map[string]string{"Cache-Control": "max-age=0, NO-STORE"},
		},
	}

	for _, tc := range bypasses {
		t.Run(tc.name, func(t *testing.T) {
			before := upstreamCalls.Load()
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(tc.body))
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			rec := httptest.NewRecorder()
			gw.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200", rec.Code)
			}
			if got := rec.Header().Get("X-SemCache"); got != "BYPASS" {
				t.Fatalf("X-SemCache = %q, want BYPASS", got)
			}
			if upstreamCalls.Load() != before+1 {
				t.Fatalf("bypass did not call upstream: before=%d after=%d", before, upstreamCalls.Load())
			}
		})
	}

	if got := gw.Stats().Bypasses; got != uint64(len(bypasses)) {
		t.Fatalf("Bypasses = %d, want %d", got, len(bypasses))
	}
}

func TestGatewayUpstreamErrorsNotCachedAndFailOpen(t *testing.T) {
	t.Run("upstream 500 never cached", func(t *testing.T) {
		cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}

		var calls atomic.Int64
		upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := calls.Add(1)
			if n == 1 {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = io.WriteString(w, `{"error":"boom"}`)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, makeCompletionJSON("ok-1", "gpt-4o", "recovered"))
		})
		embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
			return []float32{1, 0}, nil
		})
		gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
		if err != nil {
			t.Fatal(err)
		}

		body := `{"model":"gpt-4o","messages":[{"role":"user","content":"ping"}]}`
		// First call gets 500; must not be cached.
		rec1 := httptest.NewRecorder()
		gw.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if rec1.Code != http.StatusInternalServerError {
			t.Fatalf("rec1 status = %d, want 500", rec1.Code)
		}
		if rec1.Header().Get("X-SemCache") != "MISS" {
			t.Fatalf("rec1 X-SemCache = %q, want MISS", rec1.Header().Get("X-SemCache"))
		}
		if cache.Len() != 0 {
			t.Fatalf("500 response was cached: Len()=%d", cache.Len())
		}

		// Second call reaches upstream again, gets 200 and caches it.
		rec2 := httptest.NewRecorder()
		gw.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if rec2.Code != http.StatusOK || rec2.Header().Get("X-SemCache") != "MISS" {
			t.Fatalf("rec2 status=%d X-SemCache=%q", rec2.Code, rec2.Header().Get("X-SemCache"))
		}
		if calls.Load() != 2 {
			t.Fatalf("calls = %d, want 2", calls.Load())
		}

		// Third call hits cached 200.
		rec3 := httptest.NewRecorder()
		gw.ServeHTTP(rec3, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if rec3.Code != http.StatusOK || rec3.Header().Get("X-SemCache") != "HIT" || calls.Load() != 2 {
			t.Fatalf("rec3 status=%d X-SemCache=%q calls=%d", rec3.Code, rec3.Header().Get("X-SemCache"), calls.Load())
		}
	})

	t.Run("embedder outage fails open", func(t *testing.T) {
		cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}
		var calls atomic.Int64
		upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, makeCompletionJSON("ok-2", "gpt-4o", "still works"))
		})
		embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
			return nil, errors.New("embedder connection refused")
		})
		gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
		if err != nil {
			t.Fatal(err)
		}

		rec := httptest.NewRecorder()
		gw.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}`)))
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200 on embedder failure", rec.Code)
		}
		if rec.Header().Get("X-SemCache") != "BYPASS" {
			t.Fatalf("X-SemCache = %q, want BYPASS", rec.Header().Get("X-SemCache"))
		}
		if calls.Load() != 1 {
			t.Fatalf("upstream calls = %d, want 1", calls.Load())
		}
		stats := gw.Stats()
		if stats.EmbedErrors != 1 || stats.Bypasses != 1 {
			t.Fatalf("stats = %+v, want EmbedErrors=1 Bypasses=1", stats)
		}
	})

	t.Run("streaming miss and non-json 200 never cached", func(t *testing.T) {
		cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}
		var calls atomic.Int64
		upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := calls.Add(1)
			if n == 1 {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"choices\":[]}\n\ndata: [DONE]\n\n")
				return
			}
			w.Header().Set("Content-Type", "text/plain")
			_, _ = io.WriteString(w, "not valid json")
		})
		embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
			return []float32{1, 0}, nil
		})
		gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
		if err != nil {
			t.Fatal(err)
		}

		// Streaming miss passes through and is not cached.
		rec1 := httptest.NewRecorder()
		gw.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"stream me"}]}`)))
		if rec1.Code != http.StatusOK || rec1.Header().Get("X-SemCache") != "MISS" {
			t.Fatalf("stream miss status=%d X-SemCache=%q", rec1.Code, rec1.Header().Get("X-SemCache"))
		}
		if !strings.Contains(rec1.Body.String(), "data: [DONE]") {
			t.Fatalf("stream miss body = %q", rec1.Body.String())
		}
		if cache.Len() != 0 {
			t.Fatalf("streaming miss was cached: Len()=%d", cache.Len())
		}

		// Non-JSON 200 OK is not cached.
		rec2 := httptest.NewRecorder()
		gw.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"plain"}]}`)))
		if rec2.Code != http.StatusOK || rec2.Header().Get("X-SemCache") != "MISS" {
			t.Fatalf("non-json status=%d X-SemCache=%q", rec2.Code, rec2.Header().Get("X-SemCache"))
		}
		if cache.Len() != 0 {
			t.Fatalf("invalid JSON 200 response was cached: Len()=%d", cache.Len())
		}
	})

	t.Run("invalid embedder vector fails open", func(t *testing.T) {
		cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}
		var calls atomic.Int64
		upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, makeCompletionJSON("ok-3", "gpt-4o", "fallback ok"))
		})
		embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
			return []float32{0, 0}, nil // zero-norm invalid vector
		})
		gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
		if err != nil {
			t.Fatal(err)
		}

		rec := httptest.NewRecorder()
		gw.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}`)))
		if rec.Code != http.StatusOK || rec.Header().Get("X-SemCache") != "BYPASS" {
			t.Fatalf("invalid vector status=%d X-SemCache=%q", rec.Code, rec.Header().Get("X-SemCache"))
		}
		if calls.Load() != 1 || gw.Stats().EmbedErrors != 1 {
			t.Fatalf("calls=%d EmbedErrors=%d, want 1 and 1", calls.Load(), gw.Stats().EmbedErrors)
		}
	})

	t.Run("non-chat routes pass through and body limit enforced", func(t *testing.T) {
		cache, err := semcache.NewCache(semcache.Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}
		var calls atomic.Int64
		upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			if r.URL.Path == "/v1/models" {
				_, _ = io.WriteString(w, `{"data":[{"id":"gpt-4o"}]}`)
				return
			}
			w.WriteHeader(http.StatusOK)
		})
		embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
			return []float32{1, 0}, nil
		})
		gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{MaxBodyBytes: 64})
		if err != nil {
			t.Fatal(err)
		}

		recModels := httptest.NewRecorder()
		gw.ServeHTTP(recModels, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
		if recModels.Code != http.StatusOK || recModels.Header().Get("X-SemCache") != "" {
			t.Fatalf("GET /v1/models status=%d X-SemCache=%q", recModels.Code, recModels.Header().Get("X-SemCache"))
		}
		if calls.Load() != 1 {
			t.Fatalf("expected /v1/models to pass through")
		}

		bigBody := `{"model":"gpt-4o","messages":[{"role":"user","content":"` + strings.Repeat("a", 128) + `"}]}`
		recBig := httptest.NewRecorder()
		gw.ServeHTTP(recBig, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(bigBody)))
		if recBig.Code != http.StatusRequestEntityTooLarge {
			t.Fatalf("oversized body status = %d, want 413", recBig.Code)
		}
		if calls.Load() != 1 {
			t.Fatalf("oversized body should not reach upstream")
		}
	})
}

func TestGatewayMetricsAndConcurrency(t *testing.T) {
	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 64})
	if err != nil {
		t.Fatal(err)
	}
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, makeCompletionJSON("id-c", "gpt-4o", "concurrent"))
	})
	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		return []float32{1, 0}, nil
	})
	gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
	if err != nil {
		t.Fatal(err)
	}

	metrics := gw.MetricsHandler()

	// Concurrent gateway + metrics scrape under -race.
	var wg sync.WaitGroup
	for i := range 12 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := range 20 {
				if j%5 == 0 {
					mRec := httptest.NewRecorder()
					metrics.ServeHTTP(mRec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
					if mRec.Code != http.StatusOK {
						t.Errorf("metrics status = %d", mRec.Code)
					}
					continue
				}
				stream := j%3 == 0
				body := fmt.Sprintf(`{"model":"gpt-4o","stream":%t,"messages":[{"role":"user","content":"hello-%d"}]}`, stream, id%2)
				rec := httptest.NewRecorder()
				gw.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
				if rec.Code != http.StatusOK {
					t.Errorf("chat status = %d", rec.Code)
				}
			}
		}(i)
	}
	wg.Wait()

	// Verify Prometheus text metrics output and method guard.
	recPost := httptest.NewRecorder()
	metrics.ServeHTTP(recPost, httptest.NewRequest(http.MethodPost, "/metrics", nil))
	if recPost.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /metrics status = %d, want 405", recPost.Code)
	}

	recGet := httptest.NewRecorder()
	metrics.ServeHTTP(recGet, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	out := recGet.Body.String()
	for _, metric := range []string{
		"semcache_lookups_total",
		"semcache_hits_total",
		"semcache_misses_total",
		"semcache_bypasses_total",
		"semcache_stores_total",
		"semcache_evictions_total",
		"semcache_expirations_total",
		"semcache_embed_errors_total",
		"semcache_upstream_saved_total",
		"semcache_entries",
	} {
		if !strings.Contains(out, metric) {
			t.Fatalf("metrics output missing %q:\n%s", metric, out)
		}
	}
}
