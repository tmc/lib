package servebenchcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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
	for _, shape := range []string{"decode-heavy", "dynamic", "prefill-heavy"} {
		t.Run(shape, func(t *testing.T) {
			out := t.TempDir()
			var stdout, stderr bytes.Buffer
			args := []string{"-url", srv.URL, "-model", "mock", "-out", out, "-synth", shape, "-tasks", "3",
				"-vocab", vocab, "-concurrency", "2", "-delay-scale", "-1", "-tokens-per-block", "4", "-max-output-tokens", "8", "-prompt-offset", "0"}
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
			if sum.Requests == 0 || sum.FailedRequests != 0 || sum.Admitted != 3 {
				t.Errorf("requests %d failed %d admitted %d", sum.Requests, sum.FailedRequests, sum.Admitted)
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
