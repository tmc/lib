package servebenchcmd

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

// mockConfig holds the settings of servebench mock.
type mockConfig struct {
	addr      string
	model     string
	ttft      time.Duration
	itl       time.Duration
	chunk     int
	divergeAt int
	cache     bool
}

func parseMockFlags(args []string, stderr io.Writer) (*mockConfig, error) {
	var c mockConfig
	fs := flag.NewFlagSet("mock", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&c.addr, "addr", "127.0.0.1:8000", "listen `address`")
	fs.StringVar(&c.model, "model", "mock", "model `id` reported by /v1/models")
	fs.DurationVar(&c.ttft, "ttft", 50*time.Millisecond, "delay before the first text chunk")
	fs.DurationVar(&c.itl, "itl", 10*time.Millisecond, "delay between text chunks")
	fs.IntVar(&c.chunk, "chunk", 1, "output tokens per text chunk")
	fs.IntVar(&c.divergeAt, "diverge-at", -1, "change every output token from index `n` on (-1: never)")
	fs.BoolVar(&c.cache, "cache", true, "count a repeated prompt as cached tokens")
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	if fs.NArg() > 0 {
		return nil, fmt.Errorf("mock: unexpected arguments %q", fs.Args())
	}
	if c.ttft < 0 || c.itl < 0 {
		return nil, errors.New("mock: -ttft and -itl must not be negative")
	}
	if c.chunk < 1 {
		return nil, errors.New("mock: -chunk must be at least 1")
	}
	if c.divergeAt < -1 {
		return nil, errors.New("mock: -diverge-at must be -1 or a token index")
	}
	return &c, nil
}

func mockCmd(args []string, stdout, stderr io.Writer) error {
	c, err := parseMockFlags(args, stderr)
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", c.addr)
	if err != nil {
		return fmt.Errorf("mock: %w", err)
	}
	fmt.Fprintf(stdout, "servebench mock: serving http://%s\n", ln.Addr())
	return http.Serve(ln, newMockServer(c))
}

// A mockServer is a deterministic stand-in for an OpenAI-compatible
// streaming server. A request's output depends only on its prompt, its
// max_tokens and the -diverge-at setting, and its timing only on -ttft,
// -itl and -chunk. It has unbounded capacity: requests do not slow each
// other down.
type mockServer struct {
	cfg mockConfig
	mux *http.ServeMux

	mu       sync.Mutex
	seen     map[[32]byte]bool // prompts served, for the prefix cache
	nextID   int
	requests int
	prompt   int // prompt tokens
	cached   int // prompt tokens served from the prefix cache
	output   int // generated tokens
}

func newMockServer(c *mockConfig) *mockServer {
	s := &mockServer{cfg: *c, mux: http.NewServeMux(), seen: map[[32]byte]bool{}}
	s.mux.HandleFunc("POST /v1/completions", s.generate)
	s.mux.HandleFunc("POST /v1/chat/completions", s.generate)
	s.mux.HandleFunc("GET /v1/models", s.models)
	s.mux.HandleFunc("GET /version", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"version":"servebench-mock"}`)
	})
	s.mux.HandleFunc("GET /metrics", s.metrics)
	return s
}

func (s *mockServer) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.mux.ServeHTTP(w, r) }

// mockRequest is the part of a completions or chat request the mock reads.
type mockRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
	Stream    bool   `json:"stream"`
	Messages  []struct {
		Content string `json:"content"`
	} `json:"messages"`
}

// text returns the prompt, or the chat messages' contents joined by newlines.
func (q *mockRequest) text() string {
	if len(q.Messages) == 0 {
		return q.Prompt
	}
	var parts []string
	for _, m := range q.Messages {
		parts = append(parts, m.Content)
	}
	return strings.Join(parts, "\n")
}

// mockToken returns output token i for a prompt with hash h. Tokens at or
// after divergeAt (when not -1) come from a different sequence.
func mockToken(h [32]byte, i, divergeAt int) string {
	var buf [32 + 8 + 1]byte
	copy(buf[:], h[:])
	binary.LittleEndian.PutUint64(buf[32:], uint64(i))
	if divergeAt >= 0 && i >= divergeAt {
		buf[40] = 1
	}
	sum := sha256.Sum256(buf[:])
	return fmt.Sprintf(" t%04x", binary.BigEndian.Uint16(sum[:]))
}

func (s *mockServer) generate(w http.ResponseWriter, r *http.Request) {
	var q mockRequest
	if err := json.NewDecoder(r.Body).Decode(&q); err != nil {
		http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
		return
	}
	if !q.Stream {
		http.Error(w, "bad request: mock serves only stream=true", http.StatusBadRequest)
		return
	}
	if q.MaxTokens <= 0 {
		http.Error(w, "bad request: max_tokens must be positive", http.StatusBadRequest)
		return
	}
	text := q.text()
	h := sha256.Sum256([]byte(text))
	promptTokens := len(strings.Fields(text))

	s.mu.Lock()
	s.nextID++
	id := s.nextID
	s.requests++
	s.prompt += promptTokens
	cached := 0
	if s.cfg.cache && s.seen[h] {
		cached = promptTokens
	}
	s.cached += cached
	s.seen[h] = true
	s.mu.Unlock()

	chat := strings.HasSuffix(r.URL.Path, "/chat/completions")
	idStr := fmt.Sprintf("cmpl-%d", id)
	if chat {
		idStr = fmt.Sprintf("chatcmpl-%d", id)
	}
	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if fl != nil {
			fl.Flush()
		}
	}
	choice := func(s string, finish any) map[string]any {
		if chat {
			return map[string]any{"index": 0, "delta": map[string]string{"content": s}, "finish_reason": finish}
		}
		return map[string]any{"index": 0, "text": s, "finish_reason": finish}
	}
	// usage reports the prompt's cached tokens as OpenAI and vLLM do.
	usage := func(completion int) map[string]any {
		return map[string]any{
			"prompt_tokens":         promptTokens,
			"completion_tokens":     completion,
			"total_tokens":          promptTokens + completion,
			"prompt_tokens_details": map[string]int{"cached_tokens": cached},
		}
	}
	if chat {
		send(map[string]any{"id": idStr, "choices": []any{map[string]any{"index": 0, "delta": map[string]string{"role": "assistant"}}}})
	}
	for i := 0; i < q.MaxTokens; i += s.cfg.chunk {
		d := s.cfg.itl
		if i == 0 {
			d = s.cfg.ttft
		}
		select {
		case <-time.After(d):
		case <-r.Context().Done():
			return
		}
		var b strings.Builder
		end := min(i+s.cfg.chunk, q.MaxTokens)
		for j := i; j < end; j++ {
			b.WriteString(mockToken(h, j, s.cfg.divergeAt))
		}
		var finish any
		if end == q.MaxTokens {
			finish = "length"
		}
		// A running usage count on each chunk, as vLLM sends with
		// continuous_usage_stats, says how many tokens the chunk holds.
		send(map[string]any{"id": idStr, "choices": []any{choice(b.String(), finish)}, "usage": usage(end)})
		s.mu.Lock()
		s.output += end - i
		s.mu.Unlock()
	}
	send(map[string]any{"id": idStr, "choices": []any{}, "usage": usage(q.MaxTokens)})
	fmt.Fprint(w, "data: [DONE]\n\n")
	if fl != nil {
		fl.Flush()
	}
}

func (s *mockServer) models(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   []any{map[string]string{"id": s.cfg.model, "object": "model", "owned_by": "servebench-mock"}},
	})
}

// metrics serves SGLang's request and token counters, which servebench
// reads for the prefix-cache hit rate. The prefix cache works on whole
// prompts: a prompt served before counts all its tokens as cached, in these
// counters and in each response's usage.prompt_tokens_details.
func (s *mockServer) metrics(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	defer s.mu.Unlock()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	labels := fmt.Sprintf(`{model_name=%q}`, s.cfg.model)
	for _, m := range []struct {
		name, help string
		v          int
	}{
		{"sglang:prompt_tokens_total", "Number of prefill tokens processed.", s.prompt},
		{"sglang:generation_tokens_total", "Number of generation tokens processed.", s.output},
		{"sglang:num_requests_total", "Number of requests processed.", s.requests},
		{"sglang:cached_tokens_total", "Number of cached prompt tokens.", s.cached},
	} {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s counter\n%s%s %d.0\n", m.name, m.help, m.name, m.name, labels, m.v)
	}
}
