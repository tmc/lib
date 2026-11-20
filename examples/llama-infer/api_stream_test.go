//go:build !tpu

package main

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestStopFilter(t *testing.T) {
	tests := []struct {
		name   string
		stops  []string
		pieces []string
		want   string
		stop   bool
	}{
		{"no stops", nil, []string{"ab", "cd"}, "abcd", false},
		{"within piece", []string{"c"}, []string{"ab", "cd"}, "ab", true},
		{"across pieces", []string{"bc"}, []string{"ab", "cd"}, "a", true},
		{"held prefix released", []string{"bx"}, []string{"ab", "cd"}, "abcd", false},
		{"earliest of several", []string{"d", "b"}, []string{"abcd"}, "a", true},
		{"empty stop ignored", []string{""}, []string{"ab"}, "ab", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newStopFilter(tt.stops)
			var got strings.Builder
			stopped := false
			for _, p := range tt.pieces {
				out, done := f.write(p)
				got.WriteString(out)
				if done {
					stopped = true
					break
				}
			}
			got.WriteString(f.flush())
			if got.String() != tt.want || stopped != tt.stop {
				t.Errorf("got %q stopped=%v, want %q stopped=%v", got.String(), stopped, tt.want, tt.stop)
			}
		})
	}
}

// scriptBackend generates the bytes of text, one per token, and reports
// end of sequence on the token at eos (1-based; 0 never). It fails the
// decode that would produce token failAt.
type scriptBackend struct {
	text   string
	eos    int
	failAt int
	gate   chan struct{} // if set, prefill waits for it to close
}

func (b *scriptBackend) result(state *continuousbatch.State) continuousbatch.Result {
	n := state.Generated + 1
	if n == b.failAt {
		return continuousbatch.Result{Err: errors.New("injected decode failure")}
	}
	i := (n - 1) % len(b.text)
	c := b.text[i : i+1]
	return continuousbatch.Result{Token: continuousbatch.Token{ID: int32(n), Text: c}, Done: n == b.eos}
}

func (b *scriptBackend) Prefill(_ context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	b.wait()
	r := b.result(state)
	return r.Token, r.Err
}

func (b *scriptBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	b.wait()
	results := make([]continuousbatch.Result, len(requests))
	for i, r := range requests {
		results[i] = b.result(r.State)
	}
	return results
}

func (b *scriptBackend) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(states))
	for i, state := range states {
		results[i] = b.result(state)
	}
	return results
}

func (b *scriptBackend) wait() {
	if b.gate != nil {
		<-b.gate
	}
}

func (*scriptBackend) Release(*continuousbatch.State) {}
func (*scriptBackend) Close()                         {}

type streamResult struct {
	text   string
	finish string
	usage  *Usage
	err    string
	done   bool
}

func readStream(t *testing.T, body string) streamResult {
	t.Helper()
	var r streamResult
	sc := bufio.NewScanner(strings.NewReader(body))
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			r.done = true
			continue
		}
		var c struct {
			Choices []struct {
				Text  string `json:"text"`
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Usage *Usage `json:"usage"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatalf("bad event %q: %v", data, err)
		}
		for _, ch := range c.Choices {
			r.text += ch.Text + ch.Delta.Content
			if ch.FinishReason != "" {
				r.finish = ch.FinishReason
			}
		}
		if c.Usage != nil {
			r.usage = c.Usage
		}
		if c.Error != nil {
			r.err = c.Error.Message
		}
	}
	return r
}

func TestCompletionsStream(t *testing.T) {
	tests := []struct {
		name    string
		backend scriptBackend
		body    string
		want    streamResult
	}{
		{
			name:    "eos",
			backend: scriptBackend{text: "abcdefgh", eos: 3},
			body:    `{"prompt":"p","max_tokens":6,"stream":true}`,
			want:    streamResult{text: "abc", finish: "stop", done: true},
		},
		{
			name:    "ignore eos with usage",
			backend: scriptBackend{text: "abcdefgh", eos: 3},
			body:    `{"prompt":"p","max_tokens":6,"stream":true,"ignore_eos":true,"stream_options":{"include_usage":true}}`,
			want:    streamResult{text: "abcdef", finish: "length", usage: &Usage{PromptTokens: 0, CompletionTokens: 6, TotalTokens: 6}, done: true},
		},
		{
			name:    "max_completion_tokens over max_tokens",
			backend: scriptBackend{text: "abcdefgh", eos: 3},
			body:    `{"prompt":"p","max_completion_tokens":5,"max_tokens":2,"stream":true,"ignore_eos":true,"stream_options":{"include_usage":true}}`,
			want:    streamResult{text: "abcde", finish: "length", usage: &Usage{PromptTokens: 0, CompletionTokens: 5, TotalTokens: 5}, done: true},
		},
		{
			name:    "min tokens",
			backend: scriptBackend{text: "abcdefgh", eos: 3},
			body:    `{"prompt":"p","max_tokens":6,"stream":true,"min_tokens":6}`,
			want:    streamResult{text: "abcdef", finish: "length", done: true},
		},
		{
			name:    "stop string",
			backend: scriptBackend{text: "abcdefgh"},
			body:    `{"prompt":"p","max_tokens":8,"stream":true,"stop":"de"}`,
			want:    streamResult{text: "abc", finish: "stop", done: true},
		},
		{
			name:    "stop list",
			backend: scriptBackend{text: "abcdefgh"},
			body:    `{"prompt":"p","max_tokens":8,"stream":true,"stop":["zz","c"]}`,
			want:    streamResult{text: "ab", finish: "stop", done: true},
		},
		{
			// Each token is one byte, so a stream that sent each token's
			// text at once would split every multi-byte rune.
			name:    "utf-8 split across tokens",
			backend: scriptBackend{text: "aé😀中"},
			body:    `{"prompt":"p","max_tokens":10,"stream":true}`,
			want:    streamResult{text: "aé😀中", finish: "length", done: true},
		},
		{
			name:    "utf-8 split before stop",
			backend: scriptBackend{text: "é😀中x"},
			body:    `{"prompt":"p","max_tokens":10,"stream":true,"stop":"中"}`,
			want:    streamResult{text: "é😀", finish: "stop", done: true},
		},
		{
			name:    "mid-stream error",
			backend: scriptBackend{text: "abcdefgh", failAt: 3},
			body:    `{"prompt":"p","max_tokens":8,"stream":true}`,
			want:    streamResult{text: "ab", err: "decode: injected decode failure", done: true},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			sched, err := continuousbatch.New(&tt.backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous = sched
			req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(tt.body))
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, req)
			if w.Code != http.StatusOK {
				t.Fatalf("status %d: %s", w.Code, w.Body)
			}
			got := readStream(t, w.Body.String())
			if got.usage != nil && tt.want.usage != nil {
				// The prompt count is an estimate without a tokenizer.
				got.usage.PromptTokens, got.usage.TotalTokens = 0, got.usage.CompletionTokens
			}
			if got.text != tt.want.text || got.finish != tt.want.finish || got.err != tt.want.err || got.done != tt.want.done || (got.usage == nil) != (tt.want.usage == nil) || got.usage != nil && *got.usage != *tt.want.usage {
				t.Errorf("got %+v usage=%v, want %+v usage=%v", got, got.usage, tt.want, tt.want.usage)
			}
		})
	}
}

// firstWriteRecorder records the status a handler had set when it wrote
// its first body byte; zero means it wrote without calling WriteHeader.
type firstWriteRecorder struct {
	*httptest.ResponseRecorder
	header     int
	firstWrite int
	wrote      bool
}

func (r *firstWriteRecorder) WriteHeader(code int) {
	if r.header == 0 {
		r.header = code
	}
	r.ResponseRecorder.WriteHeader(code)
}

func (r *firstWriteRecorder) Write(b []byte) (int, error) {
	if !r.wrote {
		r.wrote, r.firstWrite = true, r.header
	}
	return r.ResponseRecorder.Write(b)
}

// TestCompletionsWhole checks the shape of whole responses: /v1/completions
// answers with a text_completion whose choices carry text, as OpenAI
// clients read it, and /v1/chat/completions with a message. Both carry
// the generated token IDs, which servepair hashes.
func TestCompletionsWhole(t *testing.T) {
	tests := []struct {
		name, path, body string
		want             string // the response's object, choices and token_ids, as JSON
	}{
		{"completions stop", "/v1/completions", `{"prompt":"p","max_tokens":8,"stop":["c"]}`,
			`{"object":"text_completion","choices":[{"text":"ab","index":0,"logprobs":null,"finish_reason":"stop"}],"token_ids":[1,2,3]}`},
		{"completions length", "/v1/completions", `{"prompt":"p","max_tokens":3}`,
			`{"object":"text_completion","choices":[{"text":"abc","index":0,"logprobs":null,"finish_reason":"length"}],"token_ids":[1,2,3]}`},
		{"chat", "/v1/chat/completions", `{"messages":[{"role":"user","content":"p"}],"max_tokens":3}`,
			`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"abc"},"finish_reason":"length"}],"token_ids":[1,2,3]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			sched, err := continuousbatch.New(&scriptBackend{text: "abcdefgh"}, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous = sched
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body)))
			if w.Code != http.StatusOK {
				t.Fatalf("status %d: %s", w.Code, w.Body)
			}
			var resp struct {
				Object   string            `json:"object"`
				Choices  []json.RawMessage `json:"choices"`
				TokenIDs []int32           `json:"token_ids"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			got, err := json.Marshal(resp)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tt.want {
				t.Errorf("got  %s\nwant %s", got, tt.want)
			}
		})
	}
}

func TestCompletionsRejectBeforeStream(t *testing.T) {
	// The byte tokenizer makes "abcd" four prompt tokens, and the context
	// is ten positions, so six completion tokens fit and seven do not.
	// The chat prompt adds "user: " and "\nassistant: ", 19 bytes, to
	// the message, so any chat request is over the context.
	tests := []struct {
		name    string
		path    string // default /v1/completions
		backend scriptBackend
		body    string
		status  int
		param   string // the error's param; "" for null
		code    string // the error's code; "" for null
		message string // a substring of the error's message
	}{
		{name: "fits", body: `{"prompt":"abcd","max_completion_tokens":6,"stream":true}`, status: http.StatusOK},
		{name: "over context", body: `{"prompt":"abcd","max_completion_tokens":7,"stream":true}`, status: http.StatusBadRequest, param: "prompt", code: "context_length_exceeded", message: "maximum context length is 10 tokens"},
		{name: "over context by max_tokens", body: `{"prompt":"abcd","max_tokens":7,"stream":true}`, status: http.StatusBadRequest, param: "prompt", code: "context_length_exceeded", message: "(4 in the messages, 7 in the completion)"},
		{name: "over context unstreamed", body: `{"prompt":"abcd","max_completion_tokens":7}`, status: http.StatusBadRequest, param: "prompt", code: "context_length_exceeded", message: "maximum context length"},
		{name: "chat over context", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"abcd"}],"max_tokens":1}`, status: http.StatusBadRequest, param: "messages", code: "context_length_exceeded", message: "maximum context length"},
		{name: "negative limit", body: `{"prompt":"abcd","max_completion_tokens":-1,"stream":true}`, status: http.StatusBadRequest, param: "max_completion_tokens", message: "negative"},
		{name: "negative max_tokens", body: `{"prompt":"abcd","max_tokens":-1,"stream":true}`, status: http.StatusBadRequest, param: "max_tokens", message: "negative"},
		{name: "negative min tokens", body: `{"prompt":"abcd","min_tokens":-1,"stream":true}`, status: http.StatusBadRequest, param: "min_tokens", message: "negative"},
		{name: "invalid json", body: `{"prompt":`, status: http.StatusBadRequest, message: "invalid JSON"},
		{name: "bad stop", body: `{"prompt":"abcd","stop":3,"stream":true}`, status: http.StatusBadRequest, message: "stop must be"},
		{name: "prefill failure", backend: scriptBackend{failAt: 1}, body: `{"prompt":"abcd","max_tokens":2,"stream":true}`, status: http.StatusInternalServerError, message: "injected"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := tt.backend
			backend.text = "xyz"
			srv := NewTelemetryServer(&ModelEngine{tokenizer: NewByteTokenizer()}, Config{Name: "test", MaxSeqLen: 10})
			sched, err := continuousbatch.New(&backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous = sched
			w := &firstWriteRecorder{ResponseRecorder: httptest.NewRecorder()}
			path := tt.path
			if path == "" {
				path = "/v1/completions"
			}
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(tt.body)))
			if w.firstWrite != tt.status {
				t.Fatalf("status when the body began = %d, want %d; body %s", w.firstWrite, tt.status, w.Body)
			}
			if tt.status == http.StatusOK {
				if got := readStream(t, w.Body.String()); got.err != "" || !got.done {
					t.Fatalf("stream = %+v, want a completed stream", got)
				}
				return
			}
			if ct := w.Header().Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", ct)
			}
			checkErrorBody(t, w.Body.Bytes(), tt.param, tt.code, tt.message)
		})
	}
}

// TestCompletionsQueueFull checks that a request the scheduler cannot
// admit is answered 503 with an OpenAI error, before any stream begins.
func TestCompletionsQueueFull(t *testing.T) {
	backend := &scriptBackend{text: "xyz", gate: make(chan struct{})}
	srv := NewTelemetryServer(&ModelEngine{tokenizer: NewByteTokenizer()}, Config{Name: "test", MaxSeqLen: 10})
	sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = sched.Close() })
	t.Cleanup(func() { close(backend.gate) })
	srv.continuous = sched
	// One request prefills, held at the gate, and one waits in the queue.
	for i := range 2 {
		if _, err := sched.Submit(t.Context(), continuousbatch.Request{ID: fmt.Sprint(i), PromptTokenIDs: []int32{1}, MaxTokens: 1}); err != nil {
			t.Fatalf("submit %d: %v", i, err)
		}
	}
	w := &firstWriteRecorder{ResponseRecorder: httptest.NewRecorder()}
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"prompt":"abcd","max_tokens":2,"stream":true}`)))
	if w.firstWrite != http.StatusServiceUnavailable {
		t.Fatalf("status when the body began = %d, want %d; body %s", w.firstWrite, http.StatusServiceUnavailable, w.Body)
	}
	checkErrorBody(t, w.Body.Bytes(), "", "", "queue")
}

// tokenBackend generates its tokens in order and reports end of sequence on
// the last one.
type tokenBackend struct{ tokens []continuousbatch.Token }

func (b *tokenBackend) result(state *continuousbatch.State) continuousbatch.Result {
	n := min(state.Generated, len(b.tokens)-1)
	return continuousbatch.Result{Token: b.tokens[n], Done: n == len(b.tokens)-1}
}

func (b *tokenBackend) Prefill(_ context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	return b.result(state).Token, nil
}

func (b *tokenBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(requests))
	for i, r := range requests {
		results[i] = b.result(r.State)
	}
	return results
}

func (b *tokenBackend) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(states))
	for i, state := range states {
		results[i] = b.result(state)
	}
	return results
}

func (*tokenBackend) Release(*continuousbatch.State) {}
func (*tokenBackend) Close()                         {}

// TestCompletionsOmitSpecialTokens checks that neither a stream nor a
// whole response shows the text of special tokens, including the
// end-of-turn token that ends generation, while counting them.
func TestCompletionsOmitSpecialTokens(t *testing.T) {
	const header, eot = 300, 301
	tok := NewByteTokenizer()
	tok.skip = map[int32]bool{header: true, eot: true}
	backend := tokenBackend{tokens: []continuousbatch.Token{
		{ID: 'H', Text: "H"},
		{ID: 'i', Text: "i"},
		{ID: header, Text: "<|start_header_id|>"},
		{ID: '!', Text: "!"},
		{ID: eot, Text: "<|eot_id|>"},
	}}
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			srv := NewTelemetryServer(&ModelEngine{tokenizer: tok}, Config{Name: "test"})
			sched, err := continuousbatch.New(&backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous = sched
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"p"}],"max_tokens":8,"stream":%t,"stream_options":{"include_usage":true}}`, stream)
			if !stream {
				body = `{"messages":[{"role":"user","content":"p"}],"max_tokens":8}`
			}
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
			if w.Code != http.StatusOK {
				t.Fatalf("status %d: %s", w.Code, w.Body)
			}
			var text, finish string
			var usage *Usage
			if stream {
				got := readStream(t, w.Body.String())
				text, finish, usage = got.text, got.finish, got.usage
			} else {
				var resp ChatCompletionResponse
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Fatal(err)
				}
				text, finish, usage = resp.Choices[0].Message.Content, resp.Choices[0].FinishReason, &resp.Usage
			}
			if text != "Hi!" || finish != "stop" {
				t.Errorf("content %q, finish %q; want %q, %q", text, finish, "Hi!", "stop")
			}
			if usage == nil || usage.CompletionTokens != 5 {
				t.Errorf("usage = %+v, want 5 completion tokens", usage)
			}
		})
	}
}

// checkErrorBody checks that body is an OpenAI error whose param and code
// are present, as JSON null when want is "", and whose message contains
// message.
func checkErrorBody(t *testing.T, body []byte, param, code, message string) {
	t.Helper()
	var resp struct {
		Error map[string]any `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || resp.Error == nil {
		t.Fatalf("body %q is not an error response: %v", body, err)
	}
	for key, want := range map[string]string{"param": param, "code": code} {
		got, ok := resp.Error[key]
		if !ok {
			t.Errorf("error %v has no %s, want %q or null", resp.Error, key, want)
		} else if want == "" && got != nil || want != "" && got != want {
			t.Errorf("error %s = %v, want %q (\"\" for null)", key, got, want)
		}
	}
	if msg, _ := resp.Error["message"].(string); !strings.Contains(msg, message) {
		t.Errorf("error message %q, want it to contain %q", msg, message)
	}
}

// noFlushRecorder is a ResponseWriter that cannot stream.
type noFlushRecorder struct{ w *httptest.ResponseRecorder }

func (r noFlushRecorder) Header() http.Header         { return r.w.Header() }
func (r noFlushRecorder) Write(b []byte) (int, error) { return r.w.Write(b) }
func (r noFlushRecorder) WriteHeader(code int)        { r.w.WriteHeader(code) }

// TestCompletionsErrorBodies checks that failures outside request
// validation also answer with an OpenAI error body.
func TestCompletionsErrorBodies(t *testing.T) {
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	tests := []struct {
		name       string
		method     string
		ctx        context.Context
		noFlush    bool
		continuous bool
		settings   map[string]any // bootstrap settings
		status     int
		code       string
		message    string
	}{
		{name: "method", method: http.MethodGet, status: http.StatusMethodNotAllowed, message: "method GET not allowed"},
		{name: "canceled waiting for a slot", ctx: canceled, status: http.StatusRequestTimeout, code: "timeout", message: "waiting for inference slot"},
		{name: "streaming unsupported", noFlush: true, continuous: true, status: http.StatusInternalServerError, message: "streaming is unsupported"},
		{name: "invalid tracing defaults", settings: map[string]any{"trace.iket_options": "level=bogus"}, status: http.StatusInternalServerError, message: "invalid tracing defaults"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			if tt.settings != nil {
				m, err := servesettings.New(servesettings.Options{Bootstrap: tt.settings})
				if err != nil {
					t.Fatal(err)
				}
				srv.settings = m
			}
			if tt.continuous {
				sched, err := continuousbatch.New(&scriptBackend{text: "abc"}, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = sched.Close() })
				srv.continuous = sched
			}
			method := cmp.Or(tt.method, http.MethodPost)
			req := httptest.NewRequest(method, "/v1/chat/completions", strings.NewReader(`{"prompt":"p","max_tokens":2,"stream":true}`))
			if tt.ctx != nil {
				req = req.WithContext(tt.ctx)
			}
			rec := httptest.NewRecorder()
			var w http.ResponseWriter = rec
			if tt.noFlush {
				w = noFlushRecorder{rec}
			}
			srv.ServeHTTP(w, req)
			if rec.Code != tt.status {
				t.Fatalf("status %d, want %d: %s", rec.Code, tt.status, rec.Body)
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", ct)
			}
			checkErrorBody(t, rec.Body.Bytes(), "", tt.code, tt.message)
		})
	}
}
