// SPDX-License-Identifier: Apache-2.0

package fallback

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testEdgeModel = "mlx-community/Qwen2.5-3B-Instruct-4bit"

func sampleChatReq(model string, stream bool) string {
	return fmt.Sprintf(`{"model":%q,"stream":%v,"temperature":0.2,"messages":[{"role":"user","content":"hello"}]}`, model, stream)
}

type stubEdge struct {
	name      string
	calls     atomic.Int64
	healthyFn func(ctx context.Context) error
	serveFn   func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error)
}

func (s *stubEdge) Name() string {
	if s.name != "" {
		return s.name
	}
	return "stub-edge"
}

func (s *stubEdge) Healthy(ctx context.Context) error {
	if s.healthyFn != nil {
		return s.healthyFn(ctx)
	}
	return nil
}

func (s *stubEdge) ServeChat(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
	s.calls.Add(1)
	if s.serveFn != nil {
		return s.serveFn(ctx, reqBody, stream)
	}
	return http.StatusOK, "application/json", io.NopCloser(strings.NewReader(`{"id":"edge","object":"chat.completion","choices":[]}`)), nil
}

func TestConfigValidation(t *testing.T) {
	edge := &stubEdge{}

	proxyTests := []struct {
		name    string
		cfg     ProxyConfig
		wantErr bool
	}{
		{
			name:    "empty cloud endpoint",
			cfg:     ProxyConfig{Edge: edge},
			wantErr: true,
		},
		{
			name:    "invalid cloud scheme",
			cfg:     ProxyConfig{CloudEndpoint: "ftp://api.example.com", Edge: edge},
			wantErr: true,
		},
		{
			name:    "missing cloud host",
			cfg:     ProxyConfig{CloudEndpoint: "https:///v1/chat/completions", Edge: edge},
			wantErr: true,
		},
		{
			name:    "nil edge backend",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com"},
			wantErr: true,
		},
		{
			name:    "negative max body bytes",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com", Edge: edge, MaxBodyBytes: -1},
			wantErr: true,
		},
		{
			name:    "4xx fallback status rejected",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com", Edge: edge, FallbackStatuses: []int{503, 429}},
			wantErr: true,
		},
		{
			name:    "400 fallback status rejected",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com", Edge: edge, FallbackStatuses: []int{400}},
			wantErr: true,
		},
		{
			name:    "200 fallback status rejected",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com", Edge: edge, FallbackStatuses: []int{200}},
			wantErr: true,
		},
		{
			name:    "valid default",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com", Edge: edge},
			wantErr: false,
		},
		{
			name:    "valid 502 503 504",
			cfg:     ProxyConfig{CloudEndpoint: "https://api.example.com/v1/chat/completions", Edge: edge, FallbackStatuses: []int{502, 503, 504}},
			wantErr: false,
		},
	}

	for _, tc := range proxyTests {
		t.Run("proxy/"+tc.name, func(t *testing.T) {
			if err := tc.cfg.Validate(); (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
			_, err := NewProxy(tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewProxy() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}

	if _, err := NewHTTPBackend("", testEdgeModel, nil); err == nil {
		t.Fatal("NewHTTPBackend empty endpoint: expected error")
	}
	if _, err := NewHTTPBackend("ws://127.0.0.1:8080", testEdgeModel, nil); err == nil {
		t.Fatal("NewHTTPBackend bad scheme: expected error")
	}
	if _, err := NewCLIBackend("   ", testEdgeModel, nil); err == nil {
		t.Fatal("NewCLIBackend empty binary: expected error")
	}
}

func TestCloud200BypassesEdge(t *testing.T) {
	var gotAuth string
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		var req struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := http.NewResponseController(w)
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi \"}}]}\n\n")
			_ = flusher.Flush()
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			_ = flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"cloud-1","object":"chat.completion","model":"gpt-4o"}`)
	}))
	defer cloud.Close()

	edge := &stubEdge{}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// JSON request.
	req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false)))
	req.Header.Set("Authorization", "Bearer sk-test")
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("JSON status = %d, want 200", rec.Code)
	}
	if got := rec.Header().Get(HeaderServedBy); got != ServedByCloud {
		t.Fatalf("X-Served-By = %q, want %q", got, ServedByCloud)
	}
	if got := rec.Header().Get(HeaderFallbackReason); got != "" {
		t.Fatalf("X-Fallback-Reason = %q, want empty", got)
	}
	if gotAuth != "Bearer sk-test" {
		t.Fatalf("Authorization forwarded = %q, want Bearer sk-test", gotAuth)
	}
	if !strings.Contains(rec.Body.String(), `"cloud-1"`) {
		t.Fatalf("unexpected body: %s", rec.Body.String())
	}

	// Streaming SSE request.
	sreq := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", true)))
	srec := httptest.NewRecorder()
	proxy.ServeHTTP(srec, sreq)

	if srec.Code != http.StatusOK {
		t.Fatalf("SSE status = %d, want 200", srec.Code)
	}
	if got := srec.Header().Get(HeaderServedBy); got != ServedByCloud {
		t.Fatalf("SSE X-Served-By = %q, want %q", got, ServedByCloud)
	}
	if !strings.Contains(srec.Body.String(), "data: [DONE]") {
		t.Fatalf("SSE body missing [DONE]: %s", srec.Body.String())
	}

	if edge.calls.Load() != 0 {
		t.Fatalf("edge calls = %d, want 0", edge.calls.Load())
	}
	stats := proxy.Stats()
	if stats.CloudSuccesses != 2 || stats.TotalRequests != 2 {
		t.Fatalf("stats = %+v, want TotalRequests=2 CloudSuccesses=2", stats)
	}
}

func TestCloud503FailoverHTTPBackendJSONAndSSE(t *testing.T) {
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":"overloaded"}`)
	}))
	defer cloud.Close()

	var mu sync.Mutex
	var seenModels []string
	var seenTemps []float64

	edgeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == healthPath {
			w.WriteHeader(http.StatusOK)
			return
		}
		if r.URL.Path != chatCompletionsPath {
			http.NotFound(w, r)
			return
		}
		var req struct {
			Model       string  `json:"model"`
			Stream      bool    `json:"stream"`
			Temperature float64 `json:"temperature"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		seenModels = append(seenModels, req.Model)
		seenTemps = append(seenTemps, req.Temperature)
		mu.Unlock()

		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := http.NewResponseController(w)
			_, _ = fmt.Fprintf(w, "data: {\"id\":\"e1\",\"object\":\"chat.completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"edge \"}}]}\n\n", req.Model)
			_ = flusher.Flush()
			_, _ = fmt.Fprintf(w, "data: {\"id\":\"e1\",\"object\":\"chat.completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n", req.Model)
			_ = flusher.Flush()
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			_ = flusher.Flush()
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "edge-json-1",
			"object": "chat.completion",
			"model":  req.Model,
			"choices": []map[string]any{
				{"index": 0, "message": map[string]string{"role": "assistant", "content": "from-edge-3b"}, "finish_reason": "stop"},
			},
		})
	}))
	defer edgeSrv.Close()

	edge, err := NewHTTPBackend(edgeSrv.URL, testEdgeModel, edgeSrv.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend: %v", err)
	}
	if err := edge.Healthy(context.Background()); err != nil {
		t.Fatalf("HTTPBackend.Healthy: %v", err)
	}
	if edge.Name() != "mlx-lm-serve" {
		t.Fatalf("HTTPBackend.Name() = %q, want mlx-lm-serve", edge.Name())
	}
	breaker, err := NewBreaker(BreakerConfig{
		FailureThreshold: 5,
		OpenCooldown:     30 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		Breaker:       breaker,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// 1. Non-streaming JSON failover.
	req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false)))
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("JSON failover status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get(HeaderServedBy); got != ServedByEdge {
		t.Fatalf("X-Served-By = %q, want %q", got, ServedByEdge)
	}
	if got := rec.Header().Get(HeaderFallbackReason); got != ReasonCloud503 {
		t.Fatalf("X-Fallback-Reason = %q, want %q", got, ReasonCloud503)
	}
	var resp chatCompletionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode edge JSON: %v", err)
	}
	if resp.Model != testEdgeModel {
		t.Fatalf("edge response model = %q, want %q", resp.Model, testEdgeModel)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].Message.Content != "from-edge-3b" {
		t.Fatalf("unexpected choices: %+v", resp.Choices)
	}

	// 2. Streaming SSE failover.
	sreq := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", true)))
	srec := httptest.NewRecorder()
	proxy.ServeHTTP(srec, sreq)

	if srec.Code != http.StatusOK {
		t.Fatalf("SSE failover status = %d, want 200", srec.Code)
	}
	if got := srec.Header().Get(HeaderServedBy); got != ServedByEdge {
		t.Fatalf("SSE X-Served-By = %q, want %q", got, ServedByEdge)
	}
	if got := srec.Header().Get(HeaderFallbackReason); got != ReasonCloud503 {
		t.Fatalf("SSE X-Fallback-Reason = %q, want %q", got, ReasonCloud503)
	}
	if ct := srec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("SSE Content-Type = %q, want text/event-stream", ct)
	}
	if !strings.Contains(srec.Body.String(), testEdgeModel) || !strings.Contains(srec.Body.String(), "data: [DONE]") {
		t.Fatalf("unexpected SSE body: %s", srec.Body.String())
	}

	mu.Lock()
	defer mu.Unlock()
	if len(seenModels) != 2 || seenModels[0] != testEdgeModel || seenModels[1] != testEdgeModel {
		t.Fatalf("edge received models = %v, want [%q %q]", seenModels, testEdgeModel, testEdgeModel)
	}
	if len(seenTemps) != 2 || seenTemps[0] != 0.2 || seenTemps[1] != 0.2 {
		t.Fatalf("edge received temperatures = %v, want [0.2 0.2]", seenTemps)
	}
	if stats := proxy.Stats(); stats.Cloud503Fallbacks != 2 {
		t.Fatalf("Cloud503Fallbacks = %d, want 2", stats.Cloud503Fallbacks)
	}
}

func TestCustomFallbackStatusesAndUnreachableCloud(t *testing.T) {
	var nextStatus atomic.Int32
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		code := int(nextStatus.Load())
		w.WriteHeader(code)
		_, _ = fmt.Fprintf(w, `{"status":%d}`, code)
	}))
	defer cloud.Close()

	edge := &stubEdge{}
	breaker, err := NewBreaker(BreakerConfig{FailureThreshold: 10, OpenCooldown: 10 * time.Second})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint:    cloud.URL,
		CloudClient:      cloud.Client(),
		Edge:             edge,
		Breaker:          breaker,
		FallbackStatuses: []int{502, 503, 504},
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// 502 and 504 trigger fallback.
	for _, code := range []int{http.StatusBadGateway, http.StatusGatewayTimeout} {
		nextStatus.Store(int32(code))
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
		if rec.Code != http.StatusOK {
			t.Fatalf("status %d failover: got HTTP %d, want 200", code, rec.Code)
		}
		wantReason := fmt.Sprintf("cloud-%d", code)
		if got := rec.Header().Get(HeaderFallbackReason); got != wantReason {
			t.Fatalf("status %d reason = %q, want %q", code, got, wantReason)
		}
	}

	// Unconfigured 500 passes through from cloud without invoking edge.
	beforeEdge := edge.calls.Load()
	nextStatus.Store(http.StatusInternalServerError)
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("unconfigured 500: got HTTP %d, want 500", rec.Code)
	}
	if rec.Header().Get(HeaderServedBy) != ServedByCloud {
		t.Fatalf("unconfigured 500: X-Served-By = %q, want cloud", rec.Header().Get(HeaderServedBy))
	}
	if edge.calls.Load() != beforeEdge {
		t.Fatalf("unconfigured 500 called edge")
	}

	// Closed cloud listener -> cloud-unreachable fallback.
	cloud.Close()
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
	if rec.Code != http.StatusOK {
		t.Fatalf("unreachable cloud: got HTTP %d, want 200", rec.Code)
	}
	if got := rec.Header().Get(HeaderFallbackReason); got != ReasonCloudUnreachable {
		t.Fatalf("unreachable cloud: reason = %q, want %q", got, ReasonCloudUnreachable)
	}
}

func TestBreakerLifecycleAndRetryAfterEndToEnd(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))

	var cloudCalls atomic.Int64
	var cloudStatus atomic.Int32
	var retryAfterMu sync.Mutex
	retryAfterVal := ""

	cloudStatus.Store(http.StatusServiceUnavailable)
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cloudCalls.Add(1)
		retryAfterMu.Lock()
		ra := retryAfterVal
		retryAfterMu.Unlock()
		if ra != "" {
			w.Header().Set("Retry-After", ra)
		}
		code := int(cloudStatus.Load())
		w.WriteHeader(code)
		if code == http.StatusOK {
			_, _ = io.WriteString(w, `{"id":"cloud-recovered","object":"chat.completion"}`)
		}
	}))
	defer cloud.Close()

	edge := &stubEdge{}
	breaker, err := NewBreaker(BreakerConfig{
		FailureThreshold: 2,
		OpenCooldown:     5 * time.Second,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		Breaker:       breaker,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	post := func() *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
		return rec
	}

	// First 503: breaker stays Closed (1/2).
	r1 := post()
	if r1.Header().Get(HeaderFallbackReason) != ReasonCloud503 {
		t.Fatalf("req1 reason = %q, want cloud-503", r1.Header().Get(HeaderFallbackReason))
	}
	if breaker.State() != StateClosed {
		t.Fatalf("after 1 failure: state = %v, want closed", breaker.State())
	}

	// Second 503 with Retry-After: 15 (larger than 5s OpenCooldown) trips Open.
	retryAfterMu.Lock()
	retryAfterVal = "15"
	retryAfterMu.Unlock()
	r2 := post()
	if r2.Header().Get(HeaderFallbackReason) != ReasonCloud503 {
		t.Fatalf("req2 reason = %q, want cloud-503", r2.Header().Get(HeaderFallbackReason))
	}
	if breaker.State() != StateOpen {
		t.Fatalf("after 2 failures: state = %v, want open", breaker.State())
	}
	if cloudCalls.Load() != 2 {
		t.Fatalf("cloudCalls = %d, want 2", cloudCalls.Load())
	}

	// At +10s (past 5s OpenCooldown, still inside 15s Retry-After): cloud MUST NOT be called.
	clock.Advance(10 * time.Second)
	r3 := post()
	if r3.Code != http.StatusOK || r3.Header().Get(HeaderServedBy) != ServedByEdge || r3.Header().Get(HeaderFallbackReason) != ReasonCircuitOpen {
		t.Fatalf("req3 during Retry-After: code=%d served=%q reason=%q", r3.Code, r3.Header().Get(HeaderServedBy), r3.Header().Get(HeaderFallbackReason))
	}
	if cloudCalls.Load() != 2 {
		t.Fatalf("cloud was called during Retry-After cooldown: cloudCalls=%d, want 2", cloudCalls.Load())
	}

	// At +15s: Retry-After elapsed; probe hits cloud, still fails with HTTP-date Retry-After (+20s).
	clock.Advance(5 * time.Second)
	retryAfterMu.Lock()
	retryAfterVal = clock.Now().Add(20 * time.Second).UTC().Format(http.TimeFormat)
	retryAfterMu.Unlock()
	r4 := post()
	if r4.Header().Get(HeaderFallbackReason) != ReasonCloud503 {
		t.Fatalf("req4 failed probe: reason=%q, want cloud-503", r4.Header().Get(HeaderFallbackReason))
	}
	if cloudCalls.Load() != 3 {
		t.Fatalf("cloudCalls after failed probe = %d, want 3", cloudCalls.Load())
	}

	// At +10s after HTTP-date Retry-After: still open, skips cloud.
	clock.Advance(10 * time.Second)
	r5 := post()
	if r5.Header().Get(HeaderFallbackReason) != ReasonCircuitOpen {
		t.Fatalf("req5 during HTTP-date Retry-After: reason=%q, want circuit-open", r5.Header().Get(HeaderFallbackReason))
	}
	if cloudCalls.Load() != 3 {
		t.Fatalf("cloudCalls during HTTP-date cooldown = %d, want 3", cloudCalls.Load())
	}

	// Advance past HTTP-date Retry-After; cloud recovers with 200 -> restores Closed.
	clock.Advance(10 * time.Second)
	cloudStatus.Store(http.StatusOK)
	retryAfterMu.Lock()
	retryAfterVal = ""
	retryAfterMu.Unlock()
	r6 := post()
	if r6.Code != http.StatusOK || r6.Header().Get(HeaderServedBy) != ServedByCloud {
		t.Fatalf("req6 recovery probe: code=%d served=%q", r6.Code, r6.Header().Get(HeaderServedBy))
	}
	if breaker.State() != StateClosed {
		t.Fatalf("after recovery probe: state = %v, want closed", breaker.State())
	}

	// Next request hits cloud normally.
	r7 := post()
	if r7.Header().Get(HeaderServedBy) != ServedByCloud {
		t.Fatalf("req7 after closed: served=%q, want cloud", r7.Header().Get(HeaderServedBy))
	}
	stats := proxy.Stats()
	if stats.BreakerOpenFallbacks != 2 || stats.Cloud503Fallbacks != 3 || stats.CloudSuccesses != 2 {
		t.Fatalf("stats = %+v", stats)
	}
}

// verify4xxPassthrough exercises 400/401/403/422/429 through proxy and returns
// every contract violation. Used by both TestCloud4xxNeverFailsOver and
// TestPlantedMutant_4xxFailoverDetected to prove the test oracle bites.
func verify4xxPassthrough(proxy *Proxy, setStatus func(int), edge *stubEdge, breaker *Breaker) []string {
	codes := []int{
		http.StatusBadRequest,          // 400
		http.StatusUnauthorized,        // 401
		http.StatusForbidden,           // 403
		http.StatusUnprocessableEntity, // 422
		http.StatusTooManyRequests,     // 429
	}
	var violations []string
	for _, code := range codes {
		setStatus(code)
		beforeEdge := edge.calls.Load()
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))

		wantBody := fmt.Sprintf(`{"error":{"code":"cloud_%d"}}`, code)
		if rec.Code != code {
			violations = append(violations, fmt.Sprintf("status %d: got HTTP %d", code, rec.Code))
		}
		if strings.TrimSpace(rec.Body.String()) != wantBody {
			violations = append(violations, fmt.Sprintf("status %d: body = %q, want %q", code, rec.Body.String(), wantBody))
		}
		if got := rec.Header().Get(HeaderServedBy); got != ServedByCloud {
			violations = append(violations, fmt.Sprintf("status %d: X-Served-By = %q, want cloud", code, got))
		}
		if got := rec.Header().Get(HeaderFallbackReason); got != "" {
			violations = append(violations, fmt.Sprintf("status %d: X-Fallback-Reason = %q, want empty", code, got))
		}
		if edge.calls.Load() != beforeEdge {
			violations = append(violations, fmt.Sprintf("status %d: edge backend was invoked", code))
		}
		if snap := breaker.Snapshot(); snap.State != StateClosed || snap.ConsecutiveFailures != 0 {
			violations = append(violations, fmt.Sprintf("status %d: breaker mutated to %+v", code, snap))
		}
	}
	return violations
}

func TestCloud4xxNeverFailsOver(t *testing.T) {
	var status atomic.Int32
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		code := int(status.Load())
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_, _ = fmt.Fprintf(w, `{"error":{"code":"cloud_%d"}}`, code)
	}))
	defer cloud.Close()

	edge := &stubEdge{}
	breaker, err := NewBreaker(BreakerConfig{FailureThreshold: 1, OpenCooldown: 30 * time.Second})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		Breaker:       breaker,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	violations := verify4xxPassthrough(proxy, func(c int) { status.Store(int32(c)) }, edge, breaker)
	if len(violations) > 0 {
		t.Fatalf("4xx passthrough contract failed:\n%s", strings.Join(violations, "\n"))
	}
	if stats := proxy.Stats(); stats.Cloud4xxPassthroughs != 5 {
		t.Fatalf("Cloud4xxPassthroughs = %d, want 5", stats.Cloud4xxPassthroughs)
	}
}

func TestPlantedMutant_4xxFailoverDetected(t *testing.T) {
	var status atomic.Int32
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		code := int(status.Load())
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_, _ = fmt.Fprintf(w, `{"error":{"code":"cloud_%d"}}`, code)
	}))
	defer cloud.Close()

	edge := &stubEdge{}
	breaker, err := NewBreaker(BreakerConfig{FailureThreshold: 1, OpenCooldown: 30 * time.Second})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		Breaker:       breaker,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// Control: real implementation has zero violations.
	if v := verify4xxPassthrough(proxy, func(c int) { status.Store(int32(c)) }, edge, breaker); len(v) != 0 {
		t.Fatalf("control proxy had unexpected violations: %v", v)
	}

	// Planted mutant: treat any status >= 400 as failover.
	proxy.fallbackCheck = func(code int) bool { return code >= 400 }
	mutantViolations := verify4xxPassthrough(proxy, func(c int) { status.Store(int32(c)) }, edge, breaker)
	if len(mutantViolations) == 0 {
		t.Fatal("planted mutant (status >= 400 -> failover) was NOT caught by verify4xxPassthrough")
	}
	if edge.calls.Load() == 0 {
		t.Fatal("expected mutant to erroneously invoke edge backend")
	}
	if breaker.State() != StateOpen {
		t.Fatalf("expected mutant to erroneously trip breaker, got %v", breaker.State())
	}
	t.Logf("planted mutant caught with %d contract violations (first: %s)", len(mutantViolations), mutantViolations[0])
}

func TestHalfOpenStampedeControlProxy(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))

	const totalGoroutines = 10
	var cloudProbes atomic.Int32
	var edgeFallbacks atomic.Int32
	allEdgeHit := make(chan struct{})
	var closeOnce sync.Once

	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cloudProbes.Add(1)
		// Hold the single half-open probe open until all 9 concurrent siblings
		// have routed to the edge (or safety timeout).
		select {
		case <-allEdgeHit:
		case <-time.After(2 * time.Second):
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"cloud-probe-ok","object":"chat.completion"}`)
	}))
	defer cloud.Close()

	edge := &stubEdge{
		serveFn: func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
			if edgeFallbacks.Add(1) >= totalGoroutines-1 {
				closeOnce.Do(func() { close(allEdgeHit) })
			}
			return http.StatusOK, "application/json", io.NopCloser(strings.NewReader(`{"id":"edge-during-halfopen","object":"chat.completion"}`)), nil
		},
	}

	breaker, err := NewBreaker(BreakerConfig{
		FailureThreshold: 1,
		OpenCooldown:     5 * time.Second,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	breaker.RecordFailure(false, 0) // trip Open
	clock.Advance(5 * time.Second)  // cooldown elapsed

	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		Breaker:       breaker,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	start := make(chan struct{})
	var wg sync.WaitGroup
	var servedCloud atomic.Int32
	var servedEdge atomic.Int32

	for i := 0; i < totalGoroutines; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			rec := httptest.NewRecorder()
			proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
			if rec.Code != http.StatusOK {
				t.Errorf("concurrent req status = %d, want 200", rec.Code)
				return
			}
			switch rec.Header().Get(HeaderServedBy) {
			case ServedByCloud:
				servedCloud.Add(1)
			case ServedByEdge:
				if rec.Header().Get(HeaderFallbackReason) != ReasonCircuitOpen {
					t.Errorf("edge fallback reason = %q, want %q", rec.Header().Get(HeaderFallbackReason), ReasonCircuitOpen)
				}
				servedEdge.Add(1)
			default:
				t.Errorf("unexpected X-Served-By = %q", rec.Header().Get(HeaderServedBy))
			}
		}()
	}

	close(start)
	wg.Wait()

	if got := cloudProbes.Load(); got != 1 {
		t.Fatalf("cloud probes during half-open stampede = %d, want 1", got)
	}
	if got := edgeFallbacks.Load(); got != totalGoroutines-1 {
		t.Fatalf("edge fallbacks during half-open stampede = %d, want %d", got, totalGoroutines-1)
	}
	if servedCloud.Load() != 1 || servedEdge.Load() != totalGoroutines-1 {
		t.Fatalf("servedCloud=%d servedEdge=%d, want 1 and %d", servedCloud.Load(), servedEdge.Load(), totalGoroutines-1)
	}
	if breaker.State() != StateClosed {
		t.Fatalf("breaker state after successful probe = %v, want closed", breaker.State())
	}
}

func TestDoubleOutageReturnsClean503(t *testing.T) {
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer cloud.Close()

	tests := []struct {
		name string
		edge EdgeBackend
	}{
		{
			name: "edge returns error",
			edge: &stubEdge{
				serveFn: func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
					return 0, "", nil, errors.New("connection refused")
				},
			},
		},
		{
			name: "edge returns HTTP 503",
			edge: &stubEdge{
				serveFn: func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
					return http.StatusServiceUnavailable, "text/plain", io.NopCloser(strings.NewReader("mlx OOM")), nil
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			proxy, err := NewProxy(ProxyConfig{
				CloudEndpoint: cloud.URL,
				CloudClient:   cloud.Client(),
				Edge:          tc.edge,
			})
			if err != nil {
				t.Fatalf("NewProxy: %v", err)
			}

			rec := httptest.NewRecorder()
			proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))

			if rec.Code != http.StatusServiceUnavailable {
				t.Fatalf("status = %d, want 503", rec.Code)
			}
			if got := rec.Header().Get(HeaderFallbackReason); got != ReasonEdgeUnavailable {
				t.Fatalf("X-Fallback-Reason = %q, want %q", got, ReasonEdgeUnavailable)
			}
			if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
				t.Fatalf("Content-Type = %q, want application/json", ct)
			}
			var errResp struct {
				Error struct {
					Message string `json:"message"`
					Type    string `json:"type"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &errResp); err != nil {
				t.Fatalf("decode 503 JSON error: %v (body=%s)", err, rec.Body.String())
			}
			if errResp.Error.Code != "edge_unavailable" || errResp.Error.Message == "" {
				t.Fatalf("unexpected error payload: %+v", errResp.Error)
			}
			if stats := proxy.Stats(); stats.EdgeErrors != 1 {
				t.Fatalf("EdgeErrors = %d, want 1", stats.EdgeErrors)
			}
		})
	}
}

func TestMidStreamCloudAbortDoesNotSpliceEdge(t *testing.T) {
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		rc := http.NewResponseController(w)
		_, _ = io.WriteString(w, "data: {\"id\":\"c-partial\",\"choices\":[{\"delta\":{\"content\":\"partial-from-cloud\"}}]}\n\n")
		_ = rc.Flush()
		// Abruptly sever the TCP connection mid-stream before [DONE].
		if conn, _, err := rc.Hijack(); err == nil {
			_ = conn.Close()
		}
	}))
	defer cloud.Close()

	edge := &stubEdge{
		serveFn: func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
			return http.StatusOK, "text/event-stream", io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"spliced-from-edge\"}}]}\n\ndata: [DONE]\n\n")), nil
		},
	}

	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", true))))

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if got := rec.Header().Get(HeaderServedBy); got != ServedByCloud {
		t.Fatalf("X-Served-By = %q, want %q", got, ServedByCloud)
	}
	body := rec.Body.String()
	if !strings.Contains(body, "partial-from-cloud") {
		t.Fatalf("expected partial cloud chunk in body, got %q", body)
	}
	if strings.Contains(body, "spliced-from-edge") || strings.Contains(body, "[DONE]") {
		t.Fatalf("edge response was spliced into aborted cloud stream: %q", body)
	}
	if edge.calls.Load() != 0 {
		t.Fatalf("edge was called %d times on mid-stream cloud abort, want 0", edge.calls.Load())
	}
}

func TestRequestValidationHealthzAndMetrics(t *testing.T) {
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"ok"}`)
	}))
	defer cloud.Close()

	var edgeErr atomic.Pointer[error]
	edge := &stubEdge{
		name: "mlx-test-edge",
		healthyFn: func(ctx context.Context) error {
			if p := edgeErr.Load(); p != nil {
				return *p
			}
			return nil
		},
	}

	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
		MaxBodyBytes:  64,
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// 413 Payload Too Large.
	bigBody := strings.Repeat("a", 128)
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(bigBody)))
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status = %d, want 413", rec.Code)
	}

	// 400 Malformed JSON / non-object / bad stream type.
	for _, bad := range []string{"{bad json", "[]", "null", `{"stream":"yes"}`} {
		rec = httptest.NewRecorder()
		proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(bad)))
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("body %q status = %d, want 400", bad, rec.Code)
		}
	}

	// 405 Method Not Allowed.
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, chatCompletionsPath, nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET chat status = %d, want 405", rec.Code)
	}

	// 404 Not Found.
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/unknown", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("unknown path status = %d, want 404", rec.Code)
	}

	// /healthz healthy -> 200.
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/healthz healthy status = %d, want 200", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), `"edge_healthy":true`) {
		t.Fatalf("/healthz healthy body = %s", rec.Body.String())
	}

	// /healthz unhealthy -> 503 degraded.
	downErr := errors.New("mlx server not listening")
	edgeErr.Store(&downErr)
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("/healthz unhealthy status = %d, want 503", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), `"status":"degraded"`) {
		t.Fatalf("/healthz degraded body = %s", rec.Body.String())
	}

	// HTTPBackend.Healthy returns an error when edge /health replies 503.
	unhealthyEdgeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer unhealthyEdgeSrv.Close()
	unhealthyHTTP, err := NewHTTPBackend(unhealthyEdgeSrv.URL, "", unhealthyEdgeSrv.Client())
	if err != nil {
		t.Fatalf("NewHTTPBackend unhealthy: %v", err)
	}
	if err := unhealthyHTTP.Healthy(context.Background()); err == nil {
		t.Fatal("HTTPBackend.Healthy on 503: expected error, got nil")
	}

	// ProxyConfig.EdgeModel rewrites model before invoking Edge.ServeChat.
	var rewrittenModel string
	rewriteEdge := &stubEdge{
		serveFn: func(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
			var payload struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(reqBody, &payload)
			rewrittenModel = payload.Model
			return http.StatusOK, "application/json", io.NopCloser(strings.NewReader(`{"id":"ok"}`)), nil
		},
	}
	cloud503 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer cloud503.Close()
	rewriteProxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud503.URL,
		CloudClient:   cloud503.Client(),
		Edge:          rewriteEdge,
		EdgeModel:     testEdgeModel,
	})
	if err != nil {
		t.Fatalf("NewProxy rewrite: %v", err)
	}
	rec = httptest.NewRecorder()
	rewriteProxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", false))))
	if rec.Code != http.StatusOK || rewrittenModel != testEdgeModel {
		t.Fatalf("ProxyConfig.EdgeModel rewrite: code=%d model=%q, want 200 and %q", rec.Code, rewrittenModel, testEdgeModel)
	}

	// /metrics -> 200 JSON with stats and breaker snapshot.
	rec = httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/metrics status = %d, want 200", rec.Code)
	}
	var metrics struct {
		Stats       Stats  `json:"stats"`
		EdgeBackend string `json:"edge_backend"`
		Breaker     struct {
			State string `json:"state"`
		} `json:"breaker"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &metrics); err != nil {
		t.Fatalf("decode /metrics: %v", err)
	}
	if metrics.EdgeBackend != "mlx-test-edge" || metrics.Breaker.State != "closed" {
		t.Fatalf("unexpected /metrics payload: %+v", metrics)
	}
	if metrics.Stats.TotalRequests != 5 { // 1 oversized + 4 bad JSON
		t.Fatalf("metrics TotalRequests = %d, want 5", metrics.Stats.TotalRequests)
	}
}

func TestCLIBackendJSONAndSSE(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "mock-mlx-generate.sh")
	// Script parses -model and -prompt and prints deterministic tokens.
	src := `#!/bin/sh
model=""
prompt=""
while [ $# -gt 0 ]; do
  case "$1" in
    -model) model="$2"; shift 2 ;;
    -prompt) prompt="$2"; shift 2 ;;
    *) shift ;;
  esac
done
printf 'model=%s prompt=%s\n' "$model" "$prompt"
printf 'second line ok\n'
`
	if err := os.WriteFile(script, []byte(src), 0o755); err != nil {
		t.Fatalf("write mock script: %v", err)
	}

	cli, err := NewCLIBackend(script, testEdgeModel, nil)
	if err != nil {
		t.Fatalf("NewCLIBackend: %v", err)
	}
	if err := cli.Healthy(context.Background()); err != nil {
		t.Fatalf("CLIBackend.Healthy: %v", err)
	}

	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer cloud.Close()

	proxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          cli,
		Breaker:       mustBreaker(t, 10, 30*time.Second),
	})
	if err != nil {
		t.Fatalf("NewProxy: %v", err)
	}

	// 1. Buffered JSON completion through Proxy failover.
	body := `{"model":"gpt-4o","messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"ping"}]}]}`
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("CLI JSON status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}
	if rec.Header().Get(HeaderServedBy) != ServedByEdge {
		t.Fatalf("CLI JSON X-Served-By = %q, want edge-mlx", rec.Header().Get(HeaderServedBy))
	}
	var resp chatCompletionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode CLI JSON: %v", err)
	}
	if resp.Object != "chat.completion" || resp.Model != testEdgeModel {
		t.Fatalf("unexpected CLI response header: %+v", resp)
	}
	if len(resp.Choices) != 1 || !strings.Contains(resp.Choices[0].Message.Content, "model="+testEdgeModel) || !strings.Contains(resp.Choices[0].Message.Content, "system: be brief\nuser: ping") {
		t.Fatalf("unexpected CLI content: %+v", resp.Choices)
	}

	// 2. Streaming SSE completion through Proxy failover.
	srec := httptest.NewRecorder()
	proxy.ServeHTTP(srec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", true))))
	if srec.Code != http.StatusOK {
		t.Fatalf("CLI SSE status = %d, want 200 (body=%s)", srec.Code, srec.Body.String())
	}
	if ct := srec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("CLI SSE Content-Type = %q, want text/event-stream", ct)
	}

	var assembled strings.Builder
	var sawDone, sawStop bool
	scanner := bufio.NewScanner(bytes.NewReader(srec.Body.Bytes()))
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var chunk chatCompletionChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("invalid SSE JSON chunk %q: %v", payload, err)
		}
		if chunk.Object != "chat.completion.chunk" || chunk.Model != testEdgeModel {
			t.Fatalf("unexpected SSE chunk metadata: %+v", chunk)
		}
		for _, ch := range chunk.Choices {
			assembled.WriteString(ch.Delta.Content)
			if ch.FinishReason != nil && *ch.FinishReason == "stop" {
				sawStop = true
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	if !sawDone || !sawStop {
		t.Fatalf("CLI SSE missing stop (%v) or [DONE] (%v): %s", sawStop, sawDone, srec.Body.String())
	}
	if !strings.Contains(assembled.String(), "model="+testEdgeModel+" prompt=hello") || !strings.Contains(assembled.String(), "second line ok") {
		t.Fatalf("assembled CLI SSE content = %q", assembled.String())
	}

	// 3. Failing CLI script becomes clean 503 edge-unavailable.
	failScript := filepath.Join(dir, "fail-mlx.sh")
	if err := os.WriteFile(failScript, []byte("#!/bin/sh\necho 'boom' >&2\nexit 1\n"), 0o755); err != nil {
		t.Fatalf("write fail script: %v", err)
	}
	failCLI, err := NewCLIBackend(failScript, testEdgeModel, nil)
	if err != nil {
		t.Fatalf("NewCLIBackend fail: %v", err)
	}
	failProxy, err := NewProxy(ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          failCLI,
	})
	if err != nil {
		t.Fatalf("NewProxy fail: %v", err)
	}
	for _, stream := range []bool{false, true} {
		frec := httptest.NewRecorder()
		failProxy.ServeHTTP(frec, httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(sampleChatReq("gpt-4o", stream))))
		if frec.Code != http.StatusServiceUnavailable || frec.Header().Get(HeaderFallbackReason) != ReasonEdgeUnavailable {
			t.Fatalf("failing CLI stream=%v: code=%d reason=%q", stream, frec.Code, frec.Header().Get(HeaderFallbackReason))
		}
	}
}

func mustBreaker(t *testing.T, threshold int, cooldown time.Duration) *Breaker {
	t.Helper()
	b, err := NewBreaker(BreakerConfig{
		FailureThreshold: threshold,
		OpenCooldown:     cooldown,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	return b
}
