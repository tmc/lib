// SPDX-License-Identifier: Apache-2.0

package semcache

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
)

const (
	defaultMaxBodyBytes int64 = 1 << 20 // 1 MiB
	chatCompletionsPath       = "/v1/chat/completions"
	headerSemCache            = "X-SemCache"
	headerSemCacheSim         = "X-SemCache-Similarity"
	cacheStatusHit            = "HIT"
	cacheStatusMiss           = "MISS"
	cacheStatusBypass         = "BYPASS"
)

// GatewayOptions configures a [Gateway].
type GatewayOptions struct {
	// MaxCacheTemperature is the maximum request temperature eligible for
	// caching. Requests with an explicit temperature greater than this value
	// bypass the cache. Omitted temperature is treated as 0. Default is 0.
	MaxCacheTemperature float64

	// MaxBodyBytes limits the request body size read for intercepted
	// POST /v1/chat/completions requests. Zero defaults to 1 MiB.
	MaxBodyBytes int64
}

// Gateway is an OpenAI-compatible HTTP caching proxy backed by a semantic
// [Cache] and an [Embedder].
// The zero value is not usable; construct one with [NewGateway].
type Gateway struct {
	upstream     http.Handler
	embedder     Embedder
	cache        *Cache
	maxTemp      float64
	maxBodyBytes int64

	bypasses      atomic.Uint64
	embedErrors   atomic.Uint64
	upstreamSaved atomic.Uint64
}

// NewGateway validates its arguments and returns a new [Gateway].
func NewGateway(upstream http.Handler, embedder Embedder, cache *Cache, opts GatewayOptions) (*Gateway, error) {
	if upstream == nil {
		return nil, errors.New("semcache: upstream handler must not be nil")
	}
	if embedder == nil {
		return nil, errors.New("semcache: embedder must not be nil")
	}
	if cache == nil {
		return nil, errors.New("semcache: cache must not be nil")
	}
	if math.IsNaN(opts.MaxCacheTemperature) || math.IsInf(opts.MaxCacheTemperature, 0) || opts.MaxCacheTemperature < 0 {
		return nil, errors.New("semcache: max cache temperature must be finite and non-negative")
	}
	if opts.MaxBodyBytes < 0 {
		return nil, errors.New("semcache: max body bytes must be non-negative")
	}
	maxBody := opts.MaxBodyBytes
	if maxBody == 0 {
		maxBody = defaultMaxBodyBytes
	}

	return &Gateway{
		upstream:     upstream,
		embedder:     embedder,
		cache:        cache,
		maxTemp:      opts.MaxCacheTemperature,
		maxBodyBytes: maxBody,
	}, nil
}

type chatCompletionRequest struct {
	Model       string            `json:"model"`
	Messages    []chatMessage     `json:"messages"`
	Temperature *float64          `json:"temperature"`
	Stream      bool              `json:"stream"`
	N           *int              `json:"n"`
	Tools       []json.RawMessage `json:"tools"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// ServeHTTP intercepts POST /v1/chat/completions and forwards all other
// requests directly to the upstream handler.
func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost || r.URL.Path != chatCompletionsPath {
		g.upstream.ServeHTTP(w, r)
		return
	}

	var body []byte
	if r.Body != nil {
		var err error
		body, err = io.ReadAll(io.LimitReader(r.Body, g.maxBodyBytes+1))
		_ = r.Body.Close()
		if err != nil {
			http.Error(w, "failed to read request body", http.StatusBadRequest)
			return
		}
		if int64(len(body)) > g.maxBodyBytes {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
	}

	var req chatCompletionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		g.bypass(w, r, body)
		return
	}

	if g.shouldBypass(r, &req) {
		g.bypass(w, r, body)
		return
	}

	scope, prompt := buildScopeAndPrompt(req.Model, req.Messages)
	if prompt == "" {
		g.bypass(w, r, body)
		return
	}

	vec, err := g.embedder.Embed(r.Context(), prompt)
	if err != nil {
		g.embedErrors.Add(1)
		g.bypass(w, r, body)
		return
	}

	entry, sim, hit, err := g.cache.Lookup(scope, vec)
	if err != nil {
		// Fail open if the embedder returned an invalid or mismatched vector.
		g.embedErrors.Add(1)
		g.bypass(w, r, body)
		return
	}
	if hit {
		g.upstreamSaved.Add(1)
		g.serveHit(w, req.Stream, entry, sim)
		return
	}

	// Cache miss: forward to upstream.
	forwarded := cloneRequestWithBody(r, body)
	if req.Stream {
		w.Header().Set(headerSemCache, cacheStatusMiss)
		g.upstream.ServeHTTP(w, forwarded)
		return
	}

	rec := newResponseRecorder()
	g.upstream.ServeHTTP(rec, forwarded)

	ct := rec.header.Get("Content-Type")
	respBody := rec.body.Bytes()
	if rec.status == http.StatusOK && !isEventStream(ct) && len(bytes.TrimSpace(respBody)) > 0 && json.Valid(respBody) {
		_ = g.cache.Store(scope, prompt, vec, respBody, ct)
	}

	copyHeaders(w.Header(), rec.header)
	w.Header().Set(headerSemCache, cacheStatusMiss)
	w.WriteHeader(rec.status)
	_, _ = w.Write(respBody)
}

func (g *Gateway) shouldBypass(r *http.Request, req *chatCompletionRequest) bool {
	if req.Temperature != nil && *req.Temperature > g.maxTemp {
		return true
	}
	if req.N != nil && *req.N > 1 {
		return true
	}
	if len(req.Tools) > 0 {
		return true
	}
	if hasNoCacheDirective(r.Header.Values("Cache-Control")) {
		return true
	}
	return false
}

func (g *Gateway) bypass(w http.ResponseWriter, r *http.Request, body []byte) {
	g.bypasses.Add(1)
	w.Header().Set(headerSemCache, cacheStatusBypass)
	g.upstream.ServeHTTP(w, cloneRequestWithBody(r, body))
}

func (g *Gateway) serveHit(w http.ResponseWriter, stream bool, entry Entry, sim float64) {
	w.Header().Set(headerSemCache, cacheStatusHit)
	w.Header().Set(headerSemCacheSim, strconv.FormatFloat(sim, 'f', 6, 64))

	if stream {
		writeCachedSSE(w, entry.Response)
		return
	}

	ct := entry.ContentType
	if ct == "" {
		ct = "application/json"
	}
	w.Header().Set("Content-Type", ct)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(entry.Response)
}

// Stats returns combined cache and gateway counters.
func (g *Gateway) Stats() Stats {
	s := g.cache.Stats()
	s.Bypasses = g.bypasses.Load()
	s.EmbedErrors = g.embedErrors.Load()
	s.UpstreamSaved = g.upstreamSaved.Load()
	return s
}

// MetricsHandler returns an [http.Handler] serving Prometheus-style text
// exposition counters for the gateway and underlying cache.
func (g *Gateway) MetricsHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		s := g.Stats()
		entries := g.cache.Len()
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		var buf bytes.Buffer
		fmt.Fprintf(&buf, "# HELP semcache_lookups_total Total semantic cache lookups.\n# TYPE semcache_lookups_total counter\nsemcache_lookups_total %d\n", s.Lookups)
		fmt.Fprintf(&buf, "# HELP semcache_hits_total Total semantic cache hits.\n# TYPE semcache_hits_total counter\nsemcache_hits_total %d\n", s.Hits)
		fmt.Fprintf(&buf, "# HELP semcache_misses_total Total semantic cache misses.\n# TYPE semcache_misses_total counter\nsemcache_misses_total %d\n", s.Misses)
		fmt.Fprintf(&buf, "# HELP semcache_bypasses_total Total requests bypassing the semantic cache.\n# TYPE semcache_bypasses_total counter\nsemcache_bypasses_total %d\n", s.Bypasses)
		fmt.Fprintf(&buf, "# HELP semcache_stores_total Total responses stored in the semantic cache.\n# TYPE semcache_stores_total counter\nsemcache_stores_total %d\n", s.Stores)
		fmt.Fprintf(&buf, "# HELP semcache_evictions_total Total LRU evictions from the semantic cache.\n# TYPE semcache_evictions_total counter\nsemcache_evictions_total %d\n", s.Evictions)
		fmt.Fprintf(&buf, "# HELP semcache_expirations_total Total TTL expirations from the semantic cache.\n# TYPE semcache_expirations_total counter\nsemcache_expirations_total %d\n", s.Expirations)
		fmt.Fprintf(&buf, "# HELP semcache_embed_errors_total Total embedding errors that failed open.\n# TYPE semcache_embed_errors_total counter\nsemcache_embed_errors_total %d\n", s.EmbedErrors)
		fmt.Fprintf(&buf, "# HELP semcache_upstream_saved_total Total upstream calls avoided via cache hits.\n# TYPE semcache_upstream_saved_total counter\nsemcache_upstream_saved_total %d\n", s.UpstreamSaved)
		fmt.Fprintf(&buf, "# HELP semcache_entries Current number of entries in the semantic cache.\n# TYPE semcache_entries gauge\nsemcache_entries %d\n", entries)
		w.WriteHeader(http.StatusOK)
		if r.Method != http.MethodHead {
			_, _ = w.Write(buf.Bytes())
		}
	})
}

func buildScopeAndPrompt(model string, messages []chatMessage) (Scope, string) {
	h := sha256.New()
	hasSystem := false
	type nonSysMsg struct {
		role    string
		content string
	}
	var nonSys []nonSysMsg

	for _, m := range messages {
		content := canonicalContent(m.Content)
		if m.Role == "system" {
			hasSystem = true
			fmt.Fprintf(h, "%d:%s\n", len(content), content)
			continue
		}
		nonSys = append(nonSys, nonSysMsg{role: m.Role, content: content})
	}

	var sysHash string
	if hasSystem {
		sysHash = hex.EncodeToString(h.Sum(nil))
	}

	scope := Scope{
		Model:      model,
		SystemHash: sysHash,
	}

	if len(nonSys) == 0 {
		return scope, ""
	}
	if len(nonSys) == 1 && nonSys[0].role == "user" {
		return scope, strings.TrimSpace(nonSys[0].content)
	}

	var sb strings.Builder
	for i, m := range nonSys {
		if i > 0 {
			sb.WriteByte('\n')
		}
		sb.WriteString(m.role)
		sb.WriteString(": ")
		sb.WriteString(strings.TrimSpace(m.content))
	}
	return scope, strings.TrimSpace(sb.String())
}

func canonicalContent(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return s
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, trimmed); err == nil {
		return compact.String()
	}
	return string(trimmed)
}

func hasNoCacheDirective(values []string) bool {
	for _, v := range values {
		for _, part := range strings.Split(v, ",") {
			d := strings.TrimSpace(strings.ToLower(part))
			if idx := strings.IndexByte(d, '='); idx >= 0 {
				d = strings.TrimSpace(d[:idx])
			}
			if d == "no-cache" || d == "no-store" {
				return true
			}
		}
	}
	return false
}

func isEventStream(contentType string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(contentType)), "text/event-stream")
}

func cloneRequestWithBody(r *http.Request, body []byte) *http.Request {
	cloned := r.Clone(r.Context())
	cloned.Body = io.NopCloser(bytes.NewReader(body))
	cloned.ContentLength = int64(len(body))
	return cloned
}

func copyHeaders(dst, src http.Header) {
	for k, vv := range src {
		dst[k] = append([]string(nil), vv...)
	}
}

type cachedCompletion struct {
	ID      string `json:"id"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

type sseChunk struct {
	ID      string           `json:"id"`
	Object  string           `json:"object"`
	Created int64            `json:"created"`
	Model   string           `json:"model"`
	Choices []sseChunkChoice `json:"choices"`
}

type sseChunkChoice struct {
	Index        int           `json:"index"`
	Delta        sseChunkDelta `json:"delta"`
	FinishReason *string       `json:"finish_reason"`
}

type sseChunkDelta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

func writeCachedSSE(w http.ResponseWriter, cachedJSON []byte) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)

	flusher, _ := w.(http.Flusher)
	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}

	var comp cachedCompletion
	if err := json.Unmarshal(cachedJSON, &comp); err != nil || len(comp.Choices) == 0 {
		var compact bytes.Buffer
		if json.Compact(&compact, cachedJSON) == nil {
			fmt.Fprintf(w, "data: %s\n\n", compact.Bytes())
		} else {
			fmt.Fprintf(w, "data: %s\n\n", bytes.TrimSpace(cachedJSON))
		}
		flush()
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flush()
		return
	}

	// Emit content chunk(s) and a terminal finish chunk per OpenAI SSE format.
	contentChoices := make([]sseChunkChoice, len(comp.Choices))
	finishChoices := make([]sseChunkChoice, len(comp.Choices))
	for i, ch := range comp.Choices {
		role := ch.Message.Role
		if role == "" {
			role = "assistant"
		}
		contentChoices[i] = sseChunkChoice{
			Index: ch.Index,
			Delta: sseChunkDelta{
				Role:    role,
				Content: ch.Message.Content,
			},
			FinishReason: nil,
		}
		reason := ch.FinishReason
		if reason == "" {
			reason = "stop"
		}
		finishChoices[i] = sseChunkChoice{
			Index:        ch.Index,
			Delta:        sseChunkDelta{},
			FinishReason: &reason,
		}
	}

	chunk1 := sseChunk{
		ID:      comp.ID,
		Object:  "chat.completion.chunk",
		Created: comp.Created,
		Model:   comp.Model,
		Choices: contentChoices,
	}
	if b, err := json.Marshal(chunk1); err == nil {
		fmt.Fprintf(w, "data: %s\n\n", b)
		flush()
	}

	chunk2 := sseChunk{
		ID:      comp.ID,
		Object:  "chat.completion.chunk",
		Created: comp.Created,
		Model:   comp.Model,
		Choices: finishChoices,
	}
	if b, err := json.Marshal(chunk2); err == nil {
		fmt.Fprintf(w, "data: %s\n\n", b)
		flush()
	}

	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	flush()
}

type responseRecorder struct {
	header      http.Header
	body        bytes.Buffer
	status      int
	wroteHeader bool
}

func newResponseRecorder() *responseRecorder {
	return &responseRecorder{
		header: make(http.Header),
		status: http.StatusOK,
	}
}

func (r *responseRecorder) Header() http.Header {
	return r.header
}

func (r *responseRecorder) WriteHeader(code int) {
	if r.wroteHeader {
		return
	}
	r.status = code
	r.wroteHeader = true
}

func (r *responseRecorder) Write(p []byte) (int, error) {
	if !r.wroteHeader {
		r.WriteHeader(http.StatusOK)
	}
	return r.body.Write(p)
}
