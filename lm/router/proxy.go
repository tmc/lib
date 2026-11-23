// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

const defaultMaxBodyBytes int64 = 1 << 20 // 1 MiB

// ProxyOptions configures a [Proxy].
type ProxyOptions struct {
	// MaxBodyBytes caps incoming JSON request bodies. Zero or negative defaults to 1 MiB.
	MaxBodyBytes int64
	// Escalator inspects non-streaming responses from lower tiers for refusal or
	// uncertainty signals. Nil defaults to [DefaultRefusalEscalator].
	Escalator Escalator
}

// Proxy is an OpenAI-compatible HTTP handler that routes chat completions
// across configured tier backends using a [Router].
type Proxy struct {
	router       *Router
	backends     map[string]http.Handler
	maxBodyBytes int64
	escalator    Escalator
}

// NewProxy constructs a Proxy backed by router and a handler for every tier in
// router's policy.
func NewProxy(router *Router, backends map[string]http.Handler, opts ProxyOptions) (*Proxy, error) {
	if router == nil {
		return nil, errors.New("router: nil router")
	}
	policy := router.Policy()
	copied := make(map[string]http.Handler, len(policy.Tiers))
	for _, t := range policy.Tiers {
		h := backends[t.Name]
		if h == nil {
			return nil, fmt.Errorf("router: missing backend for tier %q", t.Name)
		}
		copied[t.Name] = h
	}
	maxBytes := opts.MaxBodyBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxBodyBytes
	}
	esc := opts.Escalator
	if esc == nil {
		esc = DefaultRefusalEscalator{}
	}
	return &Proxy{
		router:       router,
		backends:     copied,
		maxBodyBytes: maxBytes,
		escalator:    esc,
	}, nil
}

// NewHTTPBackend returns an http.Handler that forwards requests to an upstream
// HTTP or HTTPS endpoint, preserving streaming SSE chunks without buffering or
// synthesizing terminal events.
func NewHTTPBackend(endpoint string, client *http.Client) (http.Handler, error) {
	u, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil {
		return nil, fmt.Errorf("router: invalid backend endpoint %q: %w", endpoint, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("router: backend endpoint %q must have http/https scheme and host", endpoint)
	}
	if client == nil {
		client = &http.Client{}
	}
	baseURL := *u
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		target := baseURL
		reqPath := r.URL.Path
		switch {
		case baseURL.Path == "" || baseURL.Path == "/":
			target.Path = reqPath
		case strings.HasSuffix(baseURL.Path, reqPath):
			target.Path = baseURL.Path
		default:
			target.Path = strings.TrimRight(baseURL.Path, "/") + "/" + strings.TrimLeft(reqPath, "/")
		}
		target.RawQuery = r.URL.RawQuery

		upReq, err := http.NewRequestWithContext(r.Context(), r.Method, target.String(), r.Body)
		if err != nil {
			writeJSONError(w, http.StatusBadGateway, "failed to construct upstream request")
			return
		}
		upReq.ContentLength = r.ContentLength
		copyHeaders(upReq.Header, r.Header)

		resp, err := client.Do(upReq)
		if err != nil {
			writeJSONError(w, http.StatusBadGateway, "upstream request failed")
			return
		}
		defer resp.Body.Close()

		copyHeaders(w.Header(), resp.Header)
		w.WriteHeader(resp.StatusCode)

		flusher, _ := w.(http.Flusher)
		buf := make([]byte, 4096)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if _, writeErr := w.Write(buf[:n]); writeErr != nil {
					return
				}
				if flusher != nil {
					flusher.Flush()
				}
			}
			if readErr != nil {
				// Stop immediately on EOF or mid-stream error; never fabricate [DONE].
				return
			}
		}
	}), nil
}

// ServeHTTP dispatches /v1/chat/completions, /v1/models, and /metrics.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/v1/chat/completions":
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		p.handleChatCompletions(w, r)
	case "/v1/models":
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		p.handleModels(w)
	case "/metrics":
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		p.handleMetrics(w)
	default:
		http.NotFound(w, r)
	}
}

func (p *Proxy) handleModels(w http.ResponseWriter) {
	type modelItem struct {
		ID            string  `json:"id"`
		Object        string  `json:"object"`
		OwnedBy       string  `json:"owned_by"`
		Tier          string  `json:"tier"`
		MinComplexity float64 `json:"min_complexity"`
	}
	policy := p.router.Policy()
	items := make([]modelItem, 0, len(policy.Tiers))
	for _, t := range policy.Tiers {
		items = append(items, modelItem{
			ID:            t.Model,
			Object:        "model",
			OwnedBy:       "router",
			Tier:          t.Name,
			MinComplexity: t.MinComplexity,
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   items,
	})
}

func (p *Proxy) handleMetrics(w http.ResponseWriter) {
	writeJSON(w, http.StatusOK, p.router.Stats())
}

func (p *Proxy) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.ContentLength > p.maxBodyBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds maximum size")
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, p.maxBodyBytes+1))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}
	if int64(len(body)) > p.maxBodyBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds maximum size")
		return
	}

	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil || payload == nil {
		writeJSONError(w, http.StatusBadRequest, "malformed JSON request body")
		return
	}

	rawMsgs, hasMsgs := payload["messages"]
	if !hasMsgs {
		writeJSONError(w, http.StatusBadRequest, "missing messages field")
		return
	}
	messages, err := parseMessages(rawMsgs)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid messages field")
		return
	}

	stream := false
	if rawStream, ok := payload["stream"]; ok {
		if err := json.Unmarshal(rawStream, &stream); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid stream field")
			return
		}
	}

	override := strings.TrimSpace(r.Header.Get("X-Router-Tier"))
	decision, err := p.router.Route(messages, override)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if stream {
		p.serveStreaming(w, r, payload, decision)
		return
	}
	p.serveNonStreaming(w, r, payload, decision)
}

func (p *Proxy) serveStreaming(w http.ResponseWriter, r *http.Request, payload map[string]json.RawMessage, decision Decision) {
	rewritten, err := rewriteModel(payload, decision.Tier.Model)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to rewrite model")
		return
	}
	backendReq := buildBackendRequest(r, rewritten)
	rec := &streamObserver{
		w:        w,
		decision: decision,
	}
	p.backends[decision.Tier.Name].ServeHTTP(rec, backendReq)

	if rec.status == 0 || (rec.status >= 200 && rec.status < 300) {
		promptTok, compTok := rec.usage(decision.Features.TokenEstimate)
		p.router.RecordUsage(decision.Tier.Name, promptTok, compTok, false)
	}
}

func (p *Proxy) serveNonStreaming(w http.ResponseWriter, r *http.Request, payload map[string]json.RawMessage, decision Decision) {
	rewritten, err := rewriteModel(payload, decision.Tier.Model)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to rewrite model")
		return
	}
	firstBuf := newBufferedResponse()
	p.backends[decision.Tier.Name].ServeHTTP(firstBuf, buildBackendRequest(r, rewritten))

	finalBuf := firstBuf
	origTier := decision.Tier

	if !decision.Overridden && p.escalator != nil && firstBuf.status >= 200 && firstBuf.status < 300 {
		if p.escalator.ShouldEscalate(firstBuf.body.Bytes()) {
			if nextTier, ok := p.router.NextTier(decision.Tier.Name); ok {
				p1, c1 := extractUsage(firstBuf.body.Bytes(), decision.Features.TokenEstimate)
				nextBody, err := rewriteModel(payload, nextTier.Model)
				if err != nil {
					writeJSONError(w, http.StatusInternalServerError, "failed to rewrite escalated model")
					return
				}
				secondBuf := newBufferedResponse()
				p.backends[nextTier.Name].ServeHTTP(secondBuf, buildBackendRequest(r, nextBody))

				decision.Tier = nextTier
				decision.Escalated = true
				finalBuf = secondBuf

				p2, c2 := extractUsage(secondBuf.body.Bytes(), decision.Features.TokenEstimate)
				p.router.RecordEscalation(origTier.Name, p1, c1, nextTier.Name, p2, c2)
			}
		}
	}

	if !decision.Escalated && finalBuf.status >= 200 && finalBuf.status < 300 {
		p1, c1 := extractUsage(finalBuf.body.Bytes(), decision.Features.TokenEstimate)
		p.router.RecordUsage(decision.Tier.Name, p1, c1, false)
	}

	copyHeaders(w.Header(), finalBuf.header)
	w.Header().Del("Content-Length")
	stampRoutingHeaders(w.Header(), decision)
	w.WriteHeader(finalBuf.status)
	_, _ = w.Write(finalBuf.body.Bytes())
}

func parseMessages(raw json.RawMessage) ([]Message, error) {
	var items []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(raw, &items); err != nil {
		return nil, err
	}
	msgs := make([]Message, 0, len(items))
	for _, it := range items {
		var content string
		if len(it.Content) > 0 && string(it.Content) != "null" {
			if err := json.Unmarshal(it.Content, &content); err != nil {
				// Support OpenAI multi-part content arrays containing text blocks.
				var parts []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				}
				if err2 := json.Unmarshal(it.Content, &parts); err2 != nil {
					return nil, err
				}
				var b strings.Builder
				for _, part := range parts {
					if part.Text != "" {
						if b.Len() > 0 {
							b.WriteByte('\n')
						}
						b.WriteString(part.Text)
					}
				}
				content = b.String()
			}
		}
		msgs = append(msgs, Message{Role: it.Role, Content: content})
	}
	return msgs, nil
}

func rewriteModel(payload map[string]json.RawMessage, model string) ([]byte, error) {
	rawModel, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	cloned := make(map[string]json.RawMessage, len(payload)+1)
	for k, v := range payload {
		cloned[k] = v
	}
	cloned["model"] = rawModel
	return json.Marshal(cloned)
}

func buildBackendRequest(orig *http.Request, body []byte) *http.Request {
	req := orig.Clone(orig.Context())
	req.RequestURI = ""
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(body)), nil
	}
	req.ContentLength = int64(len(body))
	req.Header = orig.Header.Clone()
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Content-Length", strconv.Itoa(len(body)))
	return req
}

func stampRoutingHeaders(h http.Header, d Decision) {
	h.Set("X-Routed-Tier", d.Tier.Name)
	h.Set("X-Routed-Model", d.Tier.Model)
	h.Set("X-Complexity-Score", strconv.FormatFloat(d.Features.Complexity, 'f', 4, 64))
	h.Set("X-Routed-Escalated", strconv.FormatBool(d.Escalated))
}

func extractUsage(respBody []byte, fallbackPromptTokens int) (promptTokens, completionTokens int) {
	var env struct {
		Usage *struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(respBody, &env); err == nil && env.Usage != nil {
		if env.Usage.PromptTokens > 0 || env.Usage.CompletionTokens > 0 {
			return env.Usage.PromptTokens, env.Usage.CompletionTokens
		}
	}
	return fallbackPromptTokens, estimateTextTokens(extractAssistantText(respBody))
}

type bufferedResponse struct {
	header http.Header
	status int
	body   bytes.Buffer
}

func newBufferedResponse() *bufferedResponse {
	return &bufferedResponse{
		header: make(http.Header),
		status: http.StatusOK,
	}
}

func (b *bufferedResponse) Header() http.Header {
	return b.header
}

func (b *bufferedResponse) WriteHeader(code int) {
	b.status = code
}

func (b *bufferedResponse) Write(p []byte) (int, error) {
	return b.body.Write(p)
}

// streamObserver forwards writes directly to w, stamps routing headers once
// before the first header commit, and passively scans SSE chunks for token usage.
type streamObserver struct {
	w             http.ResponseWriter
	decision      Decision
	wroteHeader   bool
	status        int
	lineBuf       bytes.Buffer
	promptTokens  int
	compTokens    int
	hasUsage      bool
	streamedDelta strings.Builder
}

func (s *streamObserver) Header() http.Header {
	return s.w.Header()
}

func (s *streamObserver) WriteHeader(code int) {
	if s.wroteHeader {
		return
	}
	s.wroteHeader = true
	s.status = code
	stampRoutingHeaders(s.w.Header(), s.decision)
	s.w.WriteHeader(code)
}

func (s *streamObserver) Write(p []byte) (int, error) {
	if !s.wroteHeader {
		s.WriteHeader(http.StatusOK)
	}
	s.observeBytes(p)
	return s.w.Write(p)
}

func (s *streamObserver) Flush() {
	if f, ok := s.w.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *streamObserver) Unwrap() http.ResponseWriter {
	return s.w
}

func (s *streamObserver) observeBytes(p []byte) {
	s.lineBuf.Write(p)
	for {
		data := s.lineBuf.Bytes()
		idx := bytes.IndexByte(data, '\n')
		if idx < 0 {
			return
		}
		line := strings.TrimSpace(string(data[:idx]))
		s.lineBuf.Next(idx + 1)
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}
		for _, ch := range chunk.Choices {
			if ch.Delta.Content != "" {
				s.streamedDelta.WriteString(ch.Delta.Content)
			}
		}
		if chunk.Usage != nil && (chunk.Usage.PromptTokens > 0 || chunk.Usage.CompletionTokens > 0) {
			s.promptTokens = chunk.Usage.PromptTokens
			s.compTokens = chunk.Usage.CompletionTokens
			s.hasUsage = true
		}
	}
}

func (s *streamObserver) usage(fallbackPrompt int) (int, int) {
	if s.hasUsage {
		return s.promptTokens, s.compTokens
	}
	return fallbackPrompt, estimateTextTokens(s.streamedDelta.String())
}

func copyHeaders(dst, src http.Header) {
	for k, vals := range src {
		if isHopByHopHeader(k) {
			continue
		}
		dst.Del(k)
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func isHopByHopHeader(k string) bool {
	switch http.CanonicalHeaderKey(k) {
	case "Connection", "Keep-Alive", "Proxy-Authenticate",
		"Proxy-Authorization", "Te", "Trailers",
		"Transfer-Encoding", "Upgrade":
		return true
	}
	return false
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, "internal encoding error", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(b)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]string{
			"message": msg,
		},
	})
}
