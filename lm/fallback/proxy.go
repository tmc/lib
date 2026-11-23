// SPDX-License-Identifier: Apache-2.0

package fallback

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	// HeaderServedBy identifies which tier served a chat completion request.
	HeaderServedBy = "X-Served-By"

	// HeaderFallbackReason records why a request fell back or failed over.
	HeaderFallbackReason = "X-Fallback-Reason"

	// ServedByCloud indicates the primary cloud endpoint served the response.
	ServedByCloud = "cloud"

	// ServedByEdge indicates the local MLX edge backend served the response.
	ServedByEdge = "edge-mlx"

	// ReasonCircuitOpen indicates the circuit breaker routed straight to the edge.
	ReasonCircuitOpen = "circuit-open"

	// ReasonCloud503 indicates the primary cloud returned HTTP 503.
	ReasonCloud503 = "cloud-503"

	// ReasonCloudUnreachable indicates the primary cloud could not be reached.
	ReasonCloudUnreachable = "cloud-unreachable"

	// ReasonEdgeUnavailable indicates both cloud failover and edge serving failed.
	ReasonEdgeUnavailable = "edge-unavailable"

	defaultMaxBodyBytes     int64 = 4 << 20 // 4 MiB
	defaultFailureThreshold       = 3
	defaultOpenCooldown           = 30 * time.Second
)

// ProxyConfig configures a [Proxy].
// The zero value is not valid; CloudEndpoint and Edge must be set.
type ProxyConfig struct {
	// CloudEndpoint is the primary cloud API base URL (for example,
	// "https://api.openai.com") or full /v1/chat/completions URL.
	CloudEndpoint string

	// CloudClient is the HTTP client used for primary cloud requests.
	// If nil, a default http.Client is used.
	CloudClient *http.Client

	// Edge is the local edge fallback backend. Required.
	Edge EdgeBackend

	// EdgeModel, when non-empty, rewrites the "model" field in request bodies
	// before invoking Edge.ServeChat.
	EdgeModel string

	// Breaker guards failover decisions. If nil, a default breaker
	// (FailureThreshold: 3, OpenCooldown: 30s) is constructed.
	Breaker *Breaker

	// MaxBodyBytes limits incoming /v1/chat/completions request bodies.
	// If zero, defaults to 4 MiB. Negative values are rejected.
	MaxBodyBytes int64

	// FallbackStatuses lists HTTP 5xx status codes from the primary cloud that
	// trigger fallback to the edge and count as breaker failures.
	// If empty, defaults to []int{503}. Non-5xx codes (including 4xx) are
	// rejected during validation.
	FallbackStatuses []int
}

// Validate checks that c is well-formed.
func (c ProxyConfig) Validate() error {
	if _, _, err := parseEndpointURLs(c.CloudEndpoint); err != nil {
		return fmt.Errorf("fallback: invalid cloud endpoint: %w", err)
	}
	if c.Edge == nil {
		return errors.New("fallback: edge backend must not be nil")
	}
	if c.MaxBodyBytes < 0 {
		return fmt.Errorf("fallback: max body bytes must be non-negative, got %d", c.MaxBodyBytes)
	}
	for _, code := range c.FallbackStatuses {
		if code < 500 || code > 599 {
			return fmt.Errorf("fallback: fallback status %d must be a 5xx server error", code)
		}
	}
	return nil
}

// Stats holds request and failover counters for a [Proxy].
type Stats struct {
	TotalRequests        uint64 `json:"total_requests"`
	CloudSuccesses       uint64 `json:"cloud_successes"`
	Cloud503Fallbacks    uint64 `json:"cloud_503_fallbacks"`
	BreakerOpenFallbacks uint64 `json:"breaker_open_fallbacks"`
	Cloud4xxPassthroughs uint64 `json:"cloud_4xx_passthroughs"`
	EdgeErrors           uint64 `json:"edge_errors"`
}

// Proxy is an [http.Handler] that forwards POST /v1/chat/completions to a
// primary cloud API and fails over to a local MLX [EdgeBackend] on HTTP 503
// (or other configured 5xx/transport outages) under a circuit [Breaker].
// It also serves GET /healthz and GET /metrics.
// The zero value is not usable; construct one with [NewProxy].
type Proxy struct {
	cloudChatURL     string
	cloudClient      *http.Client
	edge             EdgeBackend
	edgeModel        string
	breaker          *Breaker
	maxBodyBytes     int64
	fallbackStatuses map[int]struct{}

	// fallbackCheck is an internal test seam for planted-mutant verification.
	fallbackCheck func(int) bool

	totalRequests        atomic.Uint64
	cloudSuccesses       atomic.Uint64
	cloud503Fallbacks    atomic.Uint64
	breakerOpenFallbacks atomic.Uint64
	cloud4xxPassthroughs atomic.Uint64
	edgeErrors           atomic.Uint64
}

// NewProxy validates cfg and returns a ready [Proxy].
func NewProxy(cfg ProxyConfig) (*Proxy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cloudChatURL, _, err := parseEndpointURLs(cfg.CloudEndpoint)
	if err != nil {
		return nil, fmt.Errorf("fallback: invalid cloud endpoint: %w", err)
	}
	cloudClient := cfg.CloudClient
	if cloudClient == nil {
		cloudClient = &http.Client{}
	}
	breaker := cfg.Breaker
	if breaker == nil {
		breaker, err = NewBreaker(BreakerConfig{
			FailureThreshold: defaultFailureThreshold,
			OpenCooldown:     defaultOpenCooldown,
		})
		if err != nil {
			return nil, err
		}
	}
	maxBody := cfg.MaxBodyBytes
	if maxBody == 0 {
		maxBody = defaultMaxBodyBytes
	}
	statuses := make(map[int]struct{})
	if len(cfg.FallbackStatuses) == 0 {
		statuses[http.StatusServiceUnavailable] = struct{}{}
	} else {
		for _, code := range cfg.FallbackStatuses {
			statuses[code] = struct{}{}
		}
	}
	return &Proxy{
		cloudChatURL:     cloudChatURL,
		cloudClient:      cloudClient,
		edge:             cfg.Edge,
		edgeModel:        strings.TrimSpace(cfg.EdgeModel),
		breaker:          breaker,
		maxBodyBytes:     maxBody,
		fallbackStatuses: statuses,
	}, nil
}

// Stats returns a point-in-time snapshot of the proxy's counters.
func (p *Proxy) Stats() Stats {
	return Stats{
		TotalRequests:        p.totalRequests.Load(),
		CloudSuccesses:       p.cloudSuccesses.Load(),
		Cloud503Fallbacks:    p.cloud503Fallbacks.Load(),
		BreakerOpenFallbacks: p.breakerOpenFallbacks.Load(),
		Cloud4xxPassthroughs: p.cloud4xxPassthroughs.Load(),
		EdgeErrors:           p.edgeErrors.Load(),
	}
}

// ServeHTTP dispatches /v1/chat/completions, /healthz, and /metrics.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case chatCompletionsPath:
		p.handleChatCompletions(w, r)
	case "/healthz":
		p.handleHealthz(w, r)
	case "/metrics":
		p.handleMetrics(w, r)
	default:
		http.NotFound(w, r)
	}
}

func (p *Proxy) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "only POST is allowed")
		return
	}

	p.totalRequests.Add(1)

	reqBody, err := readLimitedBody(r.Body, p.maxBodyBytes)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "request_too_large", fmt.Sprintf("request body exceeds limit of %d bytes", p.maxBodyBytes))
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "read_error", "failed to read request body")
		return
	}

	stream, err := parseStreamFlag(reqBody)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}

	probe, state := p.breaker.Allow()
	if state == StateOpen || (state == StateHalfOpen && !probe) {
		p.breakerOpenFallbacks.Add(1)
		p.serveEdge(w, r.Context(), reqBody, stream, ReasonCircuitOpen)
		return
	}

	recorded := false
	defer func() {
		if probe && !recorded {
			p.breaker.ReleaseProbe()
		}
	}()

	cloudReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, p.cloudChatURL, bytes.NewReader(reqBody))
	if err != nil {
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", "internal_error", "failed to construct upstream request")
		return
	}
	cloudReq.Header.Set("Content-Type", "application/json")
	copyForwardHeaders(cloudReq.Header, r.Header)

	resp, err := p.cloudClient.Do(cloudReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		p.breaker.RecordFailure(probe, 0)
		recorded = true
		p.cloud503Fallbacks.Add(1)
		p.serveEdge(w, r.Context(), reqBody, stream, ReasonCloudUnreachable)
		return
	}

	// 2xx: cloud succeeded. Once response headers are written and streaming
	// begins, a mid-stream disconnect stops cleanly without splicing edge output.
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		defer resp.Body.Close()
		p.breaker.RecordSuccess(probe)
		recorded = true
		p.cloudSuccesses.Add(1)

		copyResponseHeaders(w.Header(), resp.Header)
		w.Header().Set(HeaderServedBy, ServedByCloud)
		w.WriteHeader(resp.StatusCode)

		isSSE := stream || strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
		_ = copyStream(w, resp.Body, isSSE)
		return
	}

	// Configured fallback statuses (default: 503) trip the breaker and fail over.
	if p.shouldFallbackStatus(resp.StatusCode) {
		retryAfter := parseRetryAfter(resp.Header.Get("Retry-After"), p.breaker.now())
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		_ = resp.Body.Close()

		p.breaker.RecordFailure(probe, retryAfter)
		recorded = true
		p.cloud503Fallbacks.Add(1)

		reason := ReasonCloud503
		if resp.StatusCode != http.StatusServiceUnavailable {
			reason = fmt.Sprintf("cloud-%d", resp.StatusCode)
		}
		p.serveEdge(w, r.Context(), reqBody, stream, reason)
		return
	}

	// 4xx client errors always pass straight through without tripping the
	// breaker or invoking the edge backend.
	defer resp.Body.Close()
	if resp.StatusCode >= 400 && resp.StatusCode < 500 {
		p.cloud4xxPassthroughs.Add(1)
	}
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set(HeaderServedBy, ServedByCloud)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (p *Proxy) shouldFallbackStatus(code int) bool {
	if p.fallbackCheck != nil {
		return p.fallbackCheck(code)
	}
	if code < 500 || code > 599 {
		return false
	}
	_, ok := p.fallbackStatuses[code]
	return ok
}

func (p *Proxy) serveEdge(w http.ResponseWriter, ctx context.Context, reqBody []byte, stream bool, reason string) {
	edgeBody := reqBody
	if p.edgeModel != "" {
		rewritten, err := rewriteModel(reqBody, p.edgeModel)
		if err != nil {
			p.edgeErrors.Add(1)
			w.Header().Set(HeaderFallbackReason, ReasonEdgeUnavailable)
			writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "edge_unavailable", "edge request rewrite failed: "+err.Error())
			return
		}
		edgeBody = rewritten
	}

	status, contentType, body, err := p.edge.ServeChat(ctx, edgeBody, stream)
	if err != nil || body == nil || status >= 500 {
		if body != nil {
			_, _ = io.Copy(io.Discard, io.LimitReader(body, 64<<10))
			_ = body.Close()
		}
		p.edgeErrors.Add(1)
		w.Header().Set(HeaderFallbackReason, ReasonEdgeUnavailable)
		msg := "cloud primary unavailable and edge fallback failed"
		if err != nil {
			msg += ": " + err.Error()
		} else if status >= 500 {
			msg += fmt.Sprintf(": edge returned status %d", status)
		}
		writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "edge_unavailable", msg)
		return
	}
	defer body.Close()

	if contentType == "" {
		if stream {
			contentType = "text/event-stream"
		} else {
			contentType = "application/json"
		}
	}
	isSSE := stream || strings.HasPrefix(strings.ToLower(contentType), "text/event-stream")
	w.Header().Set("Content-Type", contentType)
	if isSSE {
		w.Header().Set("Cache-Control", "no-cache")
	}
	w.Header().Set(HeaderServedBy, ServedByEdge)
	w.Header().Set(HeaderFallbackReason, reason)
	w.WriteHeader(status)

	_ = copyStream(w, body, isSSE)
}

func (p *Proxy) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "only GET or HEAD is allowed")
		return
	}

	edgeErr := p.edge.Healthy(r.Context())
	statusCode := http.StatusOK
	statusLabel := "ok"
	edgeErrStr := ""
	if edgeErr != nil {
		statusCode = http.StatusServiceUnavailable
		statusLabel = "degraded"
		edgeErrStr = edgeErr.Error()
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	if r.Method == http.MethodHead {
		return
	}
	_ = json.NewEncoder(w).Encode(struct {
		Status       string `json:"status"`
		BreakerState State  `json:"breaker_state"`
		EdgeBackend  string `json:"edge_backend"`
		EdgeHealthy  bool   `json:"edge_healthy"`
		EdgeError    string `json:"edge_error,omitempty"`
	}{
		Status:       statusLabel,
		BreakerState: p.breaker.State(),
		EdgeBackend:  p.edge.Name(),
		EdgeHealthy:  edgeErr == nil,
		EdgeError:    edgeErrStr,
	})
}

func (p *Proxy) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "only GET is allowed")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(struct {
		Stats       Stats           `json:"stats"`
		Breaker     BreakerSnapshot `json:"breaker"`
		EdgeBackend string          `json:"edge_backend"`
	}{
		Stats:       p.Stats(),
		Breaker:     p.breaker.Snapshot(),
		EdgeBackend: p.edge.Name(),
	})
}

var errBodyTooLarge = errors.New("request body too large")

func readLimitedBody(r io.Reader, limit int64) ([]byte, error) {
	if r == nil {
		return nil, nil
	}
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, errBodyTooLarge
	}
	return data, nil
}

func parseStreamFlag(reqBody []byte) (bool, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(reqBody, &obj); err != nil {
		return false, fmt.Errorf("malformed JSON request body: %w", err)
	}
	if obj == nil {
		return false, errors.New("request body must be a JSON object")
	}
	rawStream, ok := obj["stream"]
	if !ok || bytes.Equal(bytes.TrimSpace(rawStream), []byte("null")) {
		return false, nil
	}
	var stream bool
	if err := json.Unmarshal(rawStream, &stream); err != nil {
		return false, errors.New("field \"stream\" must be a boolean")
	}
	return stream, nil
}

func parseRetryAfter(val string, now time.Time) time.Duration {
	val = strings.TrimSpace(val)
	if val == "" {
		return 0
	}
	if secs, err := strconv.ParseInt(val, 10, 64); err == nil {
		if secs <= 0 {
			return 0
		}
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(val); err == nil {
		if d := t.Sub(now); d > 0 {
			return d
		}
	}
	return 0
}

func copyForwardHeaders(dst, src http.Header) {
	for _, key := range []string{
		"Authorization",
		"Accept",
		"OpenAI-Organization",
		"OpenAI-Project",
		"X-Request-ID",
	} {
		if vals := src.Values(key); len(vals) > 0 {
			for _, v := range vals {
				dst.Add(key, v)
			}
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		if isHopByHopHeader(k) || strings.EqualFold(k, "Content-Length") {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func isHopByHopHeader(name string) bool {
	switch strings.ToLower(name) {
	case "connection",
		"keep-alive",
		"proxy-authenticate",
		"proxy-authorization",
		"te",
		"trailers",
		"transfer-encoding",
		"upgrade":
		return true
	default:
		return false
	}
}

func copyStream(w http.ResponseWriter, src io.Reader, flush bool) error {
	if !flush {
		_, err := io.Copy(w, src)
		return err
	}
	rc := http.NewResponseController(w)
	buf := make([]byte, 4096)
	for {
		n, readErr := src.Read(buf)
		if n > 0 {
			if _, writeErr := w.Write(buf[:n]); writeErr != nil {
				return writeErr
			}
			_ = rc.Flush()
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return nil
			}
			return readErr
		}
	}
}

func writeOpenAIError(w http.ResponseWriter, status int, errType, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		} `json:"error"`
	}{
		Error: struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		}{
			Message: msg,
			Type:    errType,
			Code:    code,
		},
	})
}
