//go:build !tpu

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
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
	r := b.result(state)
	return r.Token, r.Err
}

func (b *scriptBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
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
				Text         string `json:"text"`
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
			r.text += ch.Text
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
