package servebenchcmd

import (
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
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

// writeVocab writes a tokenizer.json whose vocabulary holds 26*26
// single-token words and some tokens that are not words.
func writeVocab(t *testing.T) string {
	t.Helper()
	vocab := map[string]int{"Ġ": 0, "ĠA": 1, "Ġa1": 2, "ab": 3}
	id := 10
	for a := 'a'; a <= 'z'; a++ {
		for b := 'a'; b <= 'z'; b++ {
			vocab["Ġ"+string(a)+string(b)] = id
			id++
		}
	}
	b, _ := json.Marshal(map[string]any{"model": map[string]any{"vocab": vocab}})
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestWordPool(t *testing.T) {
	pool, words, err := wordPool(writeVocab(t))
	if err != nil {
		t.Fatal(err)
	}
	if len(pool) != 26*26 || pool[0] != 10 || words[10] != " aa" || words[11] != " ab" {
		t.Errorf("pool %d ids from %d, words[10]=%q words[11]=%q", len(pool), pool[0], words[10], words[11])
	}
	for _, id := range []int{0, 1, 2, 3} {
		if _, ok := words[id]; ok {
			t.Errorf("id %d is not a single-token lowercase word but is in the pool", id)
		}
	}
}

// TestTraceCmdMock replays each synthetic shape against the mock server.
// The mock counts a prompt's words as its tokens, so every prompt sent as
// pool words must come back as exactly its token count.
func TestTraceCmdMock(t *testing.T) {
	srv := httptest.NewServer(newMockServer(&mockConfig{model: "mock", ttft: time.Millisecond, itl: 0, chunk: 64, divergeAt: -1, cache: true}))
	defer srv.Close()
	vocab := writeVocab(t)
	for _, tt := range []struct {
		shape string
		args  []string
	}{
		{"decode-heavy", nil},
		{"dynamic", nil},
		{"prefill-heavy", nil},
		{"long-session", []string{"-session-median-tokens", "1024", "-session-turns", "6", "-session-long-gaps", "0.5", "-session-cold-starts", "0.5"}},
	} {
		t.Run(tt.shape, func(t *testing.T) {
			out := t.TempDir()
			var stdout, stderr bytes.Buffer
			args := append([]string{"-url", srv.URL, "-model", "mock", "-out", out, "-synth", tt.shape, "-tasks", "3",
				"-vocab", vocab, "-concurrency", "2", "-delay-scale", "-1", "-tokens-per-block", "4", "-max-output-tokens", "8", "-prompt-offset", "0"}, tt.args...)
			if err := traceCmd(args, &stdout, &stderr); err != nil {
				t.Fatalf("trace: %v\n%s", err, stderr.String())
			}
			var sum traceSummary
			data, err := os.ReadFile(filepath.Join(out, "summary.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(data, &sum); err != nil {
				t.Fatal(err)
			}
			if sum.Requests == 0 || sum.FailedRequests != 0 || sum.Admitted != 3 || sum.Skipped != 0 {
				t.Errorf("requests %d failed %d admitted %d skipped %d", sum.Requests, sum.FailedRequests, sum.Admitted, sum.Skipped)
			}
			if (sum.LongSession != nil) != (tt.shape == "long-session") || sum.Seed != 1 {
				t.Errorf("summary seed %d long_session %+v", sum.Seed, sum.LongSession)
			}
			if sum.PromptChecks != sum.Requests || sum.PromptMismatches != 0 {
				t.Errorf("prompt round trip: %d of %d checks mismatched", sum.PromptMismatches, sum.PromptChecks)
			}
			if sum.Server == nil || !sum.Server.Available {
				t.Errorf("server prefix cache unavailable: %+v", sum.Server)
			}
			if sum.IdealAll.Rate == nil || sum.CeilingRecorded.Rate == nil || *sum.IdealAll.Rate <= 0 {
				t.Errorf("ideal %+v ceiling %+v", sum.IdealAll, sum.CeilingRecorded)
			}
			if sum.Score == nil || sum.Score.CompletedModelRequests != sum.Requests {
				t.Errorf("score: %+v (%s), want %d completed", sum.Score, sum.ScoreError, sum.Requests)
			}
			if !strings.Contains(stdout.String(), fmt.Sprintf("requests=%d", sum.Requests)) {
				t.Errorf("stdout %q", stdout.String())
			}
		})
	}
}

// TestTraceCmdSessionFlags checks that the long-session flags are refused
// for other shapes and reach the long-session shape.
func TestTraceCmdSessionFlags(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{"other shape", []string{"-synth", "dynamic", "-session-turns", "4"}, "-session-turns apply only to -synth long-session"},
		{"trace file", []string{"-trace", "x.jsonl", "-session-ttl", "1m"}, "-session-ttl apply only"},
		{"bad fraction", []string{"-synth", "long-session", "-session-cold-starts", "2"}, "cold-start fraction"},
		{"bad turns", []string{"-synth", "long-session", "-session-turns", "0"}, "turns must be positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args := append([]string{"-url", "http://127.0.0.1:1", "-model", "m", "-out", t.TempDir()}, tt.args...)
			err := traceCmd(args, io.Discard, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("traceCmd = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

func TestFlattenMessages(t *testing.T) {
	raw := []json.RawMessage{
		json.RawMessage(`{"role": "system", "content": "be brief"}`),
		json.RawMessage(`{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x.png"}}]}`),
		json.RawMessage(`{"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [{"id": "1"}]}`),
		json.RawMessage(`{"role": "tool", "content": null}`),
	}
	got, err := flattenMessages(raw)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"be brief", "look[image_url]", "hm\n\n[{\"id\": \"1\"}]", ""}
	for i, m := range got {
		if m["content"] != want[i] {
			t.Errorf("message %d content %q, want %q", i, m["content"], want[i])
		}
	}
}

// TestTraceSendEmptyVisibleOutput checks that a completion with no
// visible text is a response without a first token, and is counted.
func TestTraceSendEmptyVisibleOutput(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data: {\"choices\":[{\"text\":\"\",\"finish_reason\":\"length\"}]}\n\n")
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":5}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	s := &traceSender{client: srv.Client(), base: srv.URL, model: "m", words: map[int]string{1: " a", 2: " b"}, offset: 1}
	resp, err := s.Send(context.Background(), &agenttrace.Request{Tokens: []int{1, 2}, MaxTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	if resp.CompletionTokens != 5 || !resp.FirstToken.IsZero() {
		t.Errorf("completion tokens %d first token %v, want 5 and zero", resp.CompletionTokens, resp.FirstToken)
	}
	if s.emptyVisible != 1 {
		t.Errorf("empty visible count %d, want 1", s.emptyVisible)
	}
}

// readTraceRequests reads requests.jsonl in dir.
func readTraceRequests(t *testing.T, dir string) []traceRequest {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, "requests.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var rows []traceRequest
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	for d.More() {
		var r traceRequest
		if err := d.Decode(&r); err != nil {
			t.Fatal(err)
		}
		rows = append(rows, r)
	}
	return rows
}

// TestTraceRequests replays one long-session trace twice, against the
// mock server the first run warmed or against a second mock, and pairs
// the two runs' requests.jsonl rows by key. A repeated prompt is cached
// unless -cache=false, and -diverge-at below the output length changes
// every output's hash.
func TestTraceRequests(t *testing.T) {
	vocab := writeVocab(t)
	tests := []struct {
		name       string
		second     []string // mock flags of a second server; nil reuses the first
		first      []string
		wantCached bool // the second run's prompts are cached
		wantSame   bool // the runs' outputs are the same
	}{
		{"same server", nil, nil, true, true},
		{"same server -cache=false", nil, []string{"-cache=false"}, false, true},
		{"-diverge-at 2", []string{"-diverge-at", "2"}, nil, false, false},
		{"-diverge-at 8", []string{"-diverge-at", "8"}, nil, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := func(args []string) *httptest.Server {
				c, err := parseMockFlags(append([]string{"-ttft", "1ms", "-itl", "0", "-chunk", "4"}, args...), io.Discard)
				if err != nil {
					t.Fatal(err)
				}
				srv := httptest.NewServer(newMockServer(c))
				t.Cleanup(srv.Close)
				return srv
			}
			a := mock(tt.first)
			b := a
			if tt.second != nil {
				b = mock(tt.second)
			}
			run := func(srv *httptest.Server) []traceRequest {
				out := t.TempDir()
				args := []string{"-url", srv.URL, "-model", "mock", "-out", out, "-synth", "long-session", "-tasks", "3", "-seed", "7",
					"-session-median-tokens", "1024", "-session-turns", "6",
					"-vocab", vocab, "-concurrency", "2", "-delay-scale", "-1", "-tokens-per-block", "4", "-max-output-tokens", "8", "-prompt-offset", "0"}
				if err := traceCmd(args, io.Discard, io.Discard); err != nil {
					t.Fatal(err)
				}
				return readTraceRequests(t, out)
			}
			r1, r2 := run(a), run(b)
			if len(r1) == 0 || len(r1) != len(r2) {
				t.Fatalf("%d and %d rows", len(r1), len(r2))
			}
			for i := range r1 {
				x, y := &r1[i], &r2[i]
				if x.Key != y.Key || x.Task != y.Task || x.Agent != y.Agent || x.Cycle != y.Cycle || x.Index != y.Index || x.PromptTokens != y.PromptTokens {
					t.Fatalf("row %d does not pair: %+v and %+v", i, x, y)
				}
				for _, r := range []*traceRequest{x, y} {
					if r.Schema != traceRequestSchema || r.Outcome != "ok" || r.Warmup ||
						r.ServerPromptTokens == nil || *r.ServerPromptTokens != r.PromptTokens || r.PromptTokens <= 0 ||
						r.IdealCachedTokens >= r.PromptTokens || r.CachedPromptTokens == nil || r.CompletionTokens != 8 ||
						r.TTFTNs <= 0 || r.E2ENs < r.TTFTNs || len(r.OutputSHA256) != len("sha256:")+64 || !strings.HasPrefix(r.OutputSHA256, "sha256:") {
						t.Fatalf("row %d: %+v", i, r)
					}
				}
				if *x.CachedPromptTokens != 0 {
					t.Errorf("row %d: first run cached %d tokens of a new prompt", i, *x.CachedPromptTokens)
				}
				if got, want := *y.CachedPromptTokens, 0; tt.wantCached && got != y.PromptTokens || !tt.wantCached && got != want {
					t.Errorf("row %d: second run cached %d of %d tokens, want cached=%v", i, got, y.PromptTokens, tt.wantCached)
				}
				if same := x.OutputSHA256 == y.OutputSHA256; same != tt.wantSame {
					t.Errorf("row %d: outputs same=%v, want %v", i, same, tt.wantSame)
				}
			}
			for i := 1; i < len(r1); i++ {
				if r1[i-1].Key == r1[i].Key {
					t.Errorf("rows %d and %d share key %s", i-1, i, r1[i].Key)
				}
			}
		})
	}
}

// TestTraceRequestRow checks the rows of requests that did not complete
// normally, and the fields a server did not report.
func TestTraceRequestRow(t *testing.T) {
	t0 := time.Unix(100, 0)
	five := 5
	tests := []struct {
		name string
		rec  agenttrace.Record
		want string // a subset of the row, as JSON
	}{
		{"ok", agenttrace.Record{ID: "a", PromptTokens: 10, Ideal: 4, Response: &agenttrace.Response{
			PromptTokens: 11, CachedTokens: &five, CompletionTokens: 3, Start: t0, FirstToken: t0.Add(2), End: t0.Add(9), OutputSHA256: "ab"}},
			`{"key":"a","warmup":false,"outcome":"ok","prompt_tokens":10,"server_prompt_tokens":11,"cached_prompt_tokens":5,"ideal_cached_tokens":4,"ttft_ns":2,"e2e_ns":9,"completion_tokens":3,"output_sha256":"sha256:ab"}`},
		{"warmup unreported", agenttrace.Record{ID: "a", Warmup: true, PromptTokens: 10, Response: &agenttrace.Response{
			PromptTokens: -1, CompletionTokens: 1, Start: t0, FirstToken: t0.Add(2), End: t0.Add(9), OutputSHA256: "ab"}},
			`{"warmup":true,"outcome":"ok","server_prompt_tokens":null,"cached_prompt_tokens":null,"ideal_cached_tokens":0,"ttft_ns":2}`},
		{"empty visible", agenttrace.Record{ID: "a", PromptTokens: 10, Response: &agenttrace.Response{
			PromptTokens: 10, CompletionTokens: 3, Start: t0, End: t0.Add(9), OutputSHA256: "e3"}},
			`{"outcome":"empty_visible_output","ttft_ns":0,"e2e_ns":9,"completion_tokens":3,"output_sha256":"sha256:e3"}`},
		{"chat", agenttrace.Record{ID: "a", Ideal: 7, Response: &agenttrace.Response{
			PromptTokens: 10, CompletionTokens: 3, Start: t0, FirstToken: t0.Add(2), End: t0.Add(9), OutputSHA256: "ab"}},
			`{"outcome":"ok","prompt_tokens":0,"server_prompt_tokens":10,"ideal_cached_tokens":0}`},
		{"failed", agenttrace.Record{ID: "a", PromptTokens: 10, Ideal: 4, Err: errors.New("503 Service Unavailable")},
			`{"outcome":"failed","error":"503 Service Unavailable","prompt_tokens":10,"server_prompt_tokens":null,"cached_prompt_tokens":null,"ideal_cached_tokens":4,"ttft_ns":0,"e2e_ns":0,"completion_tokens":0,"output_sha256":""}`},
		{"cancelled", agenttrace.Record{ID: "a", PromptTokens: 10, Err: context.Canceled},
			`{"outcome":"cancelled","error":"context canceled","prompt_tokens":10}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := json.Marshal(traceRequestRow(&tt.rec))
			if err != nil {
				t.Fatal(err)
			}
			var got, want map[string]any
			if err := json.Unmarshal(b, &got); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(tt.want), &want); err != nil {
				t.Fatal(err)
			}
			for k, v := range want {
				if g, ok := got[k]; !ok || !reflect.DeepEqual(g, v) {
					t.Errorf("%s = %v, want %v\nrow %s", k, g, v, b)
				}
			}
		})
	}
}

// TestTraceSendCachedTokens checks that the sender takes cached tokens
// from usage.prompt_tokens_details when the server reports them.
func TestTraceSendCachedTokens(t *testing.T) {
	tests := []struct {
		name  string
		usage string
		want  *int
	}{
		{"reported", `{"prompt_tokens":3,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":2}}`, ptr(2)},
		{"zero", `{"prompt_tokens":3,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}`, ptr(0)},
		{"no details", `{"prompt_tokens":3,"completion_tokens":1}`, nil},
		{"null details", `{"prompt_tokens":3,"completion_tokens":1,"prompt_tokens_details":null}`, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprint(w, "data: {\"choices\":[{\"text\":\" x\"}]}\n\n")
				fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":%s}\n\n", tt.usage)
				fmt.Fprint(w, "data: [DONE]\n\n")
			}))
			defer srv.Close()
			s := &traceSender{client: srv.Client(), base: srv.URL, model: "m", words: map[int]string{1: " a", 2: " b"}, offset: 1}
			resp, err := s.Send(context.Background(), &agenttrace.Request{Tokens: []int{1, 2}, MaxTokens: 1})
			if err != nil {
				t.Fatal(err)
			}
			if (resp.CachedTokens == nil) != (tt.want == nil) || tt.want != nil && *resp.CachedTokens != *tt.want {
				t.Errorf("cached tokens %v, want %v", resp.CachedTokens, tt.want)
			}
			if resp.OutputSHA256 == "" || resp.End.Before(resp.FirstToken) {
				t.Errorf("output hash %q, end %v before first token %v", resp.OutputSHA256, resp.End, resp.FirstToken)
			}
		})
	}
}

// TestTraceRequestsWarmStart checks that warm-start requests have rows,
// marked warmup.
func TestTraceRequestsWarmStart(t *testing.T) {
	srv := httptest.NewServer(newMockServer(&mockConfig{model: "mock", ttft: time.Millisecond, chunk: 64, divergeAt: -1, cache: true}))
	defer srv.Close()
	out := t.TempDir()
	args := []string{"-url", srv.URL, "-model", "mock", "-out", out, "-synth", "long-session", "-tasks", "4", "-warm-start",
		"-session-median-tokens", "1024", "-session-turns", "6",
		"-vocab", writeVocab(t), "-concurrency", "2", "-delay-scale", "-1", "-tokens-per-block", "4", "-max-output-tokens", "8", "-prompt-offset", "0"}
	if err := traceCmd(args, io.Discard, io.Discard); err != nil {
		t.Fatal(err)
	}
	var sum traceSummary
	data, err := os.ReadFile(filepath.Join(out, "summary.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &sum); err != nil {
		t.Fatal(err)
	}
	rows := readTraceRequests(t, out)
	warm := 0
	for _, r := range rows {
		if r.Warmup {
			warm++
			if r.CompletionTokens != 1 {
				t.Errorf("warmup row %s: %d completion tokens, want 1", r.Key, r.CompletionTokens)
			}
		}
	}
	if len(rows) != sum.Requests || warm != sum.Warmups || warm == 0 {
		t.Errorf("%d rows, %d warmup; summary %d requests, %d warmups", len(rows), warm, sum.Requests, sum.Warmups)
	}
}
