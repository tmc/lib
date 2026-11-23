// SPDX-License-Identifier: Apache-2.0

package router_test

import (
	"bytes"
	"encoding/json"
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

	"github.com/tmc/lib/lm/router"
)

func TestProxyValidationNegative(t *testing.T) {
	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	noop := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	if _, err := router.NewProxy(nil, map[string]http.Handler{"small-8b": noop, "large-405b": noop}, router.ProxyOptions{}); err == nil {
		t.Fatal("NewProxy(nil router) = nil error, want error")
	}
	if _, err := router.NewProxy(r, map[string]http.Handler{"small-8b": noop}, router.ProxyOptions{}); err == nil {
		t.Fatal("NewProxy(missing large-405b backend) = nil error, want error")
	}
	if _, err := router.NewProxy(r, map[string]http.Handler{"small-8b": noop, "large-405b": nil}, router.ProxyOptions{}); err == nil {
		t.Fatal("NewProxy(nil large-405b handler) = nil error, want error")
	}

	for _, badURL := range []string{"", "not-a-url", "ftp://example.com", "http://", "://bad"} {
		if _, err := router.NewHTTPBackend(badURL, nil); err == nil {
			t.Errorf("NewHTTPBackend(%q) = nil error, want error", badURL)
		}
	}
}

func TestProxyJSONRoutingAndModelRewrite(t *testing.T) {
	var smallHits, largeHits atomic.Int64
	var smallLastModel, largeLastModel atomic.Value
	var smallLastTemp atomic.Value

	makeBackend := func(tier string, hits *atomic.Int64, lastModel, lastTemp *atomic.Value) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			var req struct {
				Model       string  `json:"model"`
				Temperature float64 `json:"temperature"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			lastModel.Store(req.Model)
			if lastTemp != nil {
				lastTemp.Store(req.Temperature)
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":    "chatcmpl-" + tier,
				"model": req.Model,
				"choices": []map[string]any{
					{"message": map[string]string{"role": "assistant", "content": "answered by " + tier}},
				},
				"usage": map[string]int{
					"prompt_tokens":     100,
					"completion_tokens": 50,
				},
			})
		}))
	}

	smallSrv := makeBackend("small-8b", &smallHits, &smallLastModel, &smallLastTemp)
	defer smallSrv.Close()
	largeSrv := makeBackend("large-405b", &largeHits, &largeLastModel, nil)
	defer largeSrv.Close()

	smallBackend, err := router.NewHTTPBackend(smallSrv.URL, smallSrv.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend small: %v", err)
	}
	largeBackend, err := router.NewHTTPBackend(largeSrv.URL, largeSrv.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend large: %v", err)
	}

	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	proxy, err := router.NewProxy(r, map[string]http.Handler{
		"small-8b":   smallBackend,
		"large-405b": largeBackend,
	}, router.ProxyOptions{})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}
	proxySrv := httptest.NewServer(proxy)
	defer proxySrv.Close()

	postChat := func(prompt string, extraHeader http.Header) *http.Response {
		t.Helper()
		payload := map[string]any{
			"model":       "auto",
			"temperature": 0.25,
			"messages":    []map[string]string{{"role": "user", "content": prompt}},
		}
		raw, _ := json.Marshal(payload)
		req, err := http.NewRequest(http.MethodPost, proxySrv.URL+"/v1/chat/completions", bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")
		for k, vals := range extraHeader {
			for _, v := range vals {
				req.Header.Add(k, v)
			}
		}
		resp, err := proxySrv.Client().Do(req)
		if err != nil {
			t.Fatalf("Do: %v", err)
		}
		return resp
	}

	// 1. Simple prompt -> small-8b.
	resp := postChat("What is the capital of France?", nil)
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("simple status = %d, body = %s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("X-Routed-Tier"); got != "small-8b" {
		t.Fatalf("X-Routed-Tier = %q, want small-8b", got)
	}
	if got := resp.Header.Get("X-Routed-Model"); got != "llama-3.1-8b-q4" {
		t.Fatalf("X-Routed-Model = %q, want llama-3.1-8b-q4", got)
	}
	if got := resp.Header.Get("X-Routed-Escalated"); got != "false" {
		t.Fatalf("X-Routed-Escalated = %q, want false", got)
	}
	score, err := strconv.ParseFloat(resp.Header.Get("X-Complexity-Score"), 64)
	if err != nil || score < 0 || score >= 0.45 {
		t.Fatalf("X-Complexity-Score = %q (parsed %v, err=%v), want in [0, 0.45)", resp.Header.Get("X-Complexity-Score"), score, err)
	}
	if smallLastModel.Load() != "llama-3.1-8b-q4" {
		t.Fatalf("backend saw model = %v, want llama-3.1-8b-q4", smallLastModel.Load())
	}
	if smallLastTemp.Load() != 0.25 {
		t.Fatalf("backend saw temperature = %v, want 0.25 (other JSON fields preserved)", smallLastTemp.Load())
	}
	if smallHits.Load() != 1 || largeHits.Load() != 0 {
		t.Fatalf("hits small=%d large=%d, want 1, 0", smallHits.Load(), largeHits.Load())
	}

	// 2. Low-entropy padding -> still small-8b!
	resp = postChat(strings.Repeat("hello ", 500), nil)
	resp.Body.Close()
	if got := resp.Header.Get("X-Routed-Tier"); got != "small-8b" {
		t.Fatalf("padding X-Routed-Tier = %q, want small-8b", got)
	}
	if smallHits.Load() != 2 || largeHits.Load() != 0 {
		t.Fatalf("after padding hits small=%d large=%d, want 2, 0", smallHits.Load(), largeHits.Load())
	}

	// 3. Concise proof -> large-405b!
	resp = postChat("Prove that sqrt(2) is irrational by contradiction.", nil)
	resp.Body.Close()
	if got := resp.Header.Get("X-Routed-Tier"); got != "large-405b" {
		t.Fatalf("proof X-Routed-Tier = %q, want large-405b", got)
	}
	if got := resp.Header.Get("X-Routed-Model"); got != "llama-3.1-405b-instruct" {
		t.Fatalf("proof X-Routed-Model = %q, want llama-3.1-405b-instruct", got)
	}
	if largeLastModel.Load() != "llama-3.1-405b-instruct" {
		t.Fatalf("large backend saw model = %v, want llama-3.1-405b-instruct", largeLastModel.Load())
	}
	if smallHits.Load() != 2 || largeHits.Load() != 1 {
		t.Fatalf("after proof hits small=%d large=%d, want 2, 1", smallHits.Load(), largeHits.Load())
	}

	// 4. Explicit X-Router-Tier override -> routes simple prompt to large-405b.
	hdr := http.Header{"X-Router-Tier": []string{"large-405b"}}
	resp = postChat("Hi", hdr)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Routed-Tier") != "large-405b" {
		t.Fatalf("override status=%d tier=%q, want 200 large-405b", resp.StatusCode, resp.Header.Get("X-Routed-Tier"))
	}
	if largeHits.Load() != 2 {
		t.Fatalf("large hits = %d, want 2", largeHits.Load())
	}

	// 5. Unknown X-Router-Tier -> 400 and neither backend called.
	badHdr := http.Header{"X-Router-Tier": []string{"unknown-tier"}}
	resp = postChat("Hi", badHdr)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("unknown override status = %d, want 400", resp.StatusCode)
	}
	if smallHits.Load() != 2 || largeHits.Load() != 2 {
		t.Fatalf("unknown override should not hit backends: small=%d large=%d", smallHits.Load(), largeHits.Load())
	}

	// 6. GET /v1/models lists all configured tier models.
	modelsResp, err := proxySrv.Client().Get(proxySrv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer modelsResp.Body.Close()
	if modelsResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status = %d, want 200", modelsResp.StatusCode)
	}
	var modelList struct {
		Object string `json:"object"`
		Data   []struct {
			ID   string `json:"id"`
			Tier string `json:"tier"`
		} `json:"data"`
	}
	if err := json.NewDecoder(modelsResp.Body).Decode(&modelList); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	if modelList.Object != "list" || len(modelList.Data) != 2 ||
		modelList.Data[0].ID != "llama-3.1-8b-q4" || modelList.Data[1].ID != "llama-3.1-405b-instruct" {
		t.Fatalf("unexpected /v1/models response: %+v", modelList)
	}

	// 7. GET /metrics reflects exact request counts and savings.
	metricsResp, err := proxySrv.Client().Get(proxySrv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	defer metricsResp.Body.Close()
	var stats router.Stats
	if err := json.NewDecoder(metricsResp.Body).Decode(&stats); err != nil {
		t.Fatalf("decode /metrics: %v", err)
	}
	if stats.TotalRequests != 4 || stats.TierCounts["small-8b"] != 2 || stats.TierCounts["large-405b"] != 2 {
		t.Fatalf("unexpected /metrics stats: %+v", stats)
	}
	if stats.SavingsPct <= 40.0 {
		t.Fatalf("expected >40%% savings on 2 small + 2 large requests, got %.2f%%", stats.SavingsPct)
	}
}

func TestProxyEscalationAndHonestDualCostAccounting(t *testing.T) {
	var smallCalls, largeCalls atomic.Int64

	smallBackend := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		smallCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": "llama-3.1-8b-q4",
			"choices": []map[string]any{
				{"message": map[string]string{"role": "assistant", "content": "I cannot solve this reliably; I'm not sure."}},
			},
			"usage": map[string]int{
				"prompt_tokens":     100,
				"completion_tokens": 20,
			},
		})
	})

	largeBackend := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		largeCalls.Add(1)
		var req struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Model != "llama-3.1-405b-instruct" {
			t.Errorf("escalated backend saw model %q, want llama-3.1-405b-instruct", req.Model)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": req.Model,
			"choices": []map[string]any{
				{"message": map[string]string{"role": "assistant", "content": "Solved completely by large-405b."}},
			},
			"usage": map[string]int{
				"prompt_tokens":     100,
				"completion_tokens": 200,
			},
		})
	})

	policy := standardPolicy()
	r, err := router.NewRouter(policy, nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	proxy, err := router.NewProxy(r, map[string]http.Handler{
		"small-8b":   smallBackend,
		"large-405b": largeBackend,
	}, router.ProxyOptions{Escalator: router.DefaultRefusalEscalator{}})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	reqBody := `{"model":"auto","messages":[{"role":"user","content":"What is the hidden trick here?"}]}`
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	proxy.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200, body = %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Routed-Tier") != "large-405b" {
		t.Fatalf("X-Routed-Tier = %q, want large-405b", rec.Header().Get("X-Routed-Tier"))
	}
	if rec.Header().Get("X-Routed-Model") != "llama-3.1-405b-instruct" {
		t.Fatalf("X-Routed-Model = %q, want llama-3.1-405b-instruct", rec.Header().Get("X-Routed-Model"))
	}
	if rec.Header().Get("X-Routed-Escalated") != "true" {
		t.Fatalf("X-Routed-Escalated = %q, want true", rec.Header().Get("X-Routed-Escalated"))
	}
	if !strings.Contains(rec.Body.String(), "Solved completely by large-405b.") {
		t.Fatalf("unexpected response body: %s", rec.Body.String())
	}
	if smallCalls.Load() != 1 || largeCalls.Load() != 1 {
		t.Fatalf("calls small=%d large=%d, want 1, 1", smallCalls.Load(), largeCalls.Load())
	}

	// Verify honest dual-call cost accounting:
	// Actual cost = small(100, 20) + large(100, 200).
	// Baseline cost = large(100, 200) (single direct call).
	stats := r.Stats()
	wantSmall := (100*0.05 + 20*0.10) / 1e6
	wantLarge := (100*3.00 + 200*15.00) / 1e6
	wantActual := wantSmall + wantLarge
	if stats.TotalRequests != 1 || stats.Escalations != 1 {
		t.Fatalf("TotalRequests=%d Escalations=%d, want 1, 1", stats.TotalRequests, stats.Escalations)
	}
	if math.Abs(stats.EstimatedCostUSD-wantActual) > 1e-12 {
		t.Fatalf("EstimatedCostUSD = %.12f, want %.12f (must include BOTH calls)", stats.EstimatedCostUSD, wantActual)
	}
	if math.Abs(stats.BaselineCostUSD-wantLarge) > 1e-12 {
		t.Fatalf("BaselineCostUSD = %.12f, want %.12f (single baseline call)", stats.BaselineCostUSD, wantLarge)
	}
	if stats.EstimatedCostUSD <= stats.BaselineCostUSD {
		t.Fatalf("escalated cost %.12f must exceed single-call baseline %.12f", stats.EstimatedCostUSD, stats.BaselineCostUSD)
	}

	// Explicit X-Router-Tier override must NOT escalate even on refusal.
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	req2.Header.Set("X-Router-Tier", "small-8b")
	proxy.ServeHTTP(rec2, req2)
	if rec2.Header().Get("X-Routed-Tier") != "small-8b" || rec2.Header().Get("X-Routed-Escalated") != "false" {
		t.Fatalf("override escalated unexpectedly: tier=%q escalated=%q",
			rec2.Header().Get("X-Routed-Tier"), rec2.Header().Get("X-Routed-Escalated"))
	}
	if largeCalls.Load() != 1 {
		t.Fatalf("override should not have called large backend; largeCalls=%d", largeCalls.Load())
	}
}

func TestProxySSEStreamingAndMidStreamDropDoesNotFabricateDone(t *testing.T) {
	// Normal SSE streaming server for small-8b.
	smallSSE := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Model != "llama-3.1-8b-q4" || !req.Stream {
			http.Error(w, "unexpected request", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, _ := w.(http.Flusher)
		chunks := []string{
			`data: {"choices":[{"delta":{"content":"Paris"}}]}`,
			`data: {"choices":[{"delta":{"content":"."}}],"usage":{"prompt_tokens":12,"completion_tokens":2}}`,
			`data: [DONE]`,
		}
		for _, c := range chunks {
			fmt.Fprintf(w, "%s\n\n", c)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer smallSSE.Close()

	// Dropping SSE server for large-405b: writes 1 chunk, flushes, then hijacks and closes the raw TCP socket!
	droppingLargeSSE := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "hijack unsupported", http.StatusInternalServerError)
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		chunk := "data: {\"choices\":[{\"delta\":{\"content\":\"partial proof step\"}}]}\n\n"
		_, _ = rw.WriteString("HTTP/1.1 200 OK\r\n")
		_, _ = rw.WriteString("Content-Type: text/event-stream\r\n")
		_, _ = rw.WriteString("Transfer-Encoding: chunked\r\n\r\n")
		_, _ = fmt.Fprintf(rw, "%x\r\n%s\r\n", len(chunk), chunk)
		_ = rw.Flush()
		// Close without terminating chunk or data: [DONE] to simulate mid-stream drop.
	}))
	defer droppingLargeSSE.Close()

	smallBackend, err := router.NewHTTPBackend(smallSSE.URL, smallSSE.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend small: %v", err)
	}
	largeBackend, err := router.NewHTTPBackend(droppingLargeSSE.URL, droppingLargeSSE.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend large: %v", err)
	}

	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	proxy, err := router.NewProxy(r, map[string]http.Handler{
		"small-8b":   smallBackend,
		"large-405b": largeBackend,
	}, router.ProxyOptions{})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}
	proxySrv := httptest.NewServer(proxy)
	defer proxySrv.Close()

	// 1. Clean SSE stream on small-8b.
	resp, err := proxySrv.Client().Post(
		proxySrv.URL+"/v1/chat/completions",
		"application/json",
		strings.NewReader(`{"model":"auto","stream":true,"messages":[{"role":"user","content":"What is the capital of France?"}]}`),
	)
	if err != nil {
		t.Fatalf("SSE small POST: %v", err)
	}
	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("SSE small read: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("SSE small status = %d, want 200", resp.StatusCode)
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", resp.Header.Get("Content-Type"))
	}
	if resp.Header.Get("X-Routed-Tier") != "small-8b" || resp.Header.Get("X-Routed-Escalated") != "false" {
		t.Fatalf("headers tier=%q escalated=%q", resp.Header.Get("X-Routed-Tier"), resp.Header.Get("X-Routed-Escalated"))
	}
	if !strings.Contains(string(body), `"Paris"`) || !strings.Contains(string(body), "data: [DONE]") {
		t.Fatalf("SSE body missing expected chunks: %s", body)
	}

	// 2. Mid-stream drop on large-405b MUST NOT fabricate data: [DONE].
	resp2, err := proxySrv.Client().Post(
		proxySrv.URL+"/v1/chat/completions",
		"application/json",
		strings.NewReader(`{"model":"auto","stream":true,"messages":[{"role":"user","content":"Prove that sqrt(2) is irrational by contradiction."}]}`),
	)
	if err != nil {
		t.Fatalf("SSE drop POST: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.Header.Get("X-Routed-Tier") != "large-405b" {
		t.Fatalf("drop X-Routed-Tier = %q, want large-405b", resp2.Header.Get("X-Routed-Tier"))
	}
	if !strings.Contains(string(body2), "partial proof step") {
		t.Fatalf("expected partial streamed chunk before drop, got: %q", string(body2))
	}
	if strings.Contains(string(body2), "[DONE]") {
		t.Fatalf("proxy fabricated [DONE] after upstream mid-stream drop! body=%q", string(body2))
	}
}

func TestProxyHTTPNegativeAndLimits(t *testing.T) {
	noop := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	})
	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	proxy, err := router.NewProxy(r, map[string]http.Handler{
		"small-8b":   noop,
		"large-405b": noop,
	}, router.ProxyOptions{MaxBodyBytes: 256})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	cases := []struct {
		name       string
		method     string
		path       string
		body       string
		unknownLen bool
		wantStatus int
	}{
		{"malformed_json", http.MethodPost, "/v1/chat/completions", `{"messages":[`, false, http.StatusBadRequest},
		{"non_object_json", http.MethodPost, "/v1/chat/completions", `[1,2,3]`, false, http.StatusBadRequest},
		{"missing_messages", http.MethodPost, "/v1/chat/completions", `{"model":"auto"}`, false, http.StatusBadRequest},
		{"invalid_messages_type", http.MethodPost, "/v1/chat/completions", `{"messages":"not-an-array"}`, false, http.StatusBadRequest},
		{"invalid_stream_type", http.MethodPost, "/v1/chat/completions", `{"messages":[],"stream":"yes"}`, false, http.StatusBadRequest},
		{"oversized_known_length", http.MethodPost, "/v1/chat/completions", `{"messages":[{"role":"user","content":"` + strings.Repeat("x", 300) + `"}]}`, false, http.StatusRequestEntityTooLarge},
		{"oversized_unknown_length", http.MethodPost, "/v1/chat/completions", `{"messages":[{"role":"user","content":"` + strings.Repeat("x", 300) + `"}]}`, true, http.StatusRequestEntityTooLarge},
		{"wrong_method_chat", http.MethodGet, "/v1/chat/completions", "", false, http.StatusMethodNotAllowed},
		{"wrong_method_models", http.MethodPost, "/v1/models", "", false, http.StatusMethodNotAllowed},
		{"wrong_method_metrics", http.MethodPost, "/metrics", "", false, http.StatusMethodNotAllowed},
		{"not_found_path", http.MethodGet, "/v1/unknown", "", false, http.StatusNotFound},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
			if tc.unknownLen {
				req.ContentLength = -1
			}
			rec := httptest.NewRecorder()
			proxy.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d (body=%s)", rec.Code, tc.wantStatus, rec.Body.String())
			}
		})
	}
}

func TestProxyConcurrencyRace(t *testing.T) {
	smallBackend := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":40,"completion_tokens":10}}`))
	})
	largeBackend := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"proof"}}],"usage":{"prompt_tokens":100,"completion_tokens":150}}`))
	})

	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	proxy, err := router.NewProxy(r, map[string]http.Handler{
		"small-8b":   smallBackend,
		"large-405b": largeBackend,
	}, router.ProxyOptions{})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	const workers = 16
	const iters = 25
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func(id int) {
			defer wg.Done()
			for i := range iters {
				prompt := "What is the capital of France?"
				if (id+i)%3 == 0 {
					prompt = "Prove that sqrt(2) is irrational by contradiction."
				}
				body, _ := json.Marshal(map[string]any{
					"model":    "auto",
					"messages": []map[string]string{{"role": "user", "content": prompt}},
				})
				rec := httptest.NewRecorder()
				req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
				proxy.ServeHTTP(rec, req)
				if rec.Code != http.StatusOK {
					t.Errorf("chat status = %d", rec.Code)
					return
				}

				mRec := httptest.NewRecorder()
				proxy.ServeHTTP(mRec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
				if mRec.Code != http.StatusOK {
					t.Errorf("metrics status = %d", mRec.Code)
					return
				}
			}
		}(w)
	}
	wg.Wait()

	stats := r.Stats()
	want := uint64(workers * iters)
	if stats.TotalRequests != want {
		t.Fatalf("TotalRequests = %d, want %d", stats.TotalRequests, want)
	}
}
