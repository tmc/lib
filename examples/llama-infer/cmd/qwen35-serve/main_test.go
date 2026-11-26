package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/examples/llama-infer/internal/qwen35"
)

type mockStepper struct {
	maxObservedBatch atomic.Int32
	emitEOSOnStep    int32 // if > 0, emit EOS token 10 when pos >= emitEOSOnStep
}

func (m *mockStepper) PrefillBatch(slots []int32, _ [][]int32) ([]int32, error) {
	out := make([]int32, len(slots))
	for i := range out {
		out[i] = 1 // "a"
	}
	return out, nil
}

func (m *mockStepper) ForwardBatch(tokens, _, positions []int32, _ bool) ([]int32, [][]float32, error) {
	b := int32(len(tokens))
	for {
		cur := m.maxObservedBatch.Load()
		if b <= cur || m.maxObservedBatch.CompareAndSwap(cur, b) {
			break
		}
	}
	out := make([]int32, len(tokens))
	for i := range out {
		if m.emitEOSOnStep > 0 && positions[i] >= m.emitEOSOnStep {
			out[i] = 10 // <|im_end|>
		} else {
			out[i] = 1 // "a"
		}
	}
	return out, nil, nil
}

func testTokenizer(t *testing.T) *qwen35.Tokenizer {
	t.Helper()
	raw := []byte(`{
		"added_tokens": [
			{"id": 10, "content": "<|im_end|>", "special": true},
			{"id": 11, "content": "<|endoftext|>", "special": true}
		],
		"model": {
			"type": "BPE",
			"vocab": {"H": 0, "a": 1, "i": 2, "Hi": 3},
			"merges": ["H i"]
		}
	}`)
	tok, err := qwen35.ParseTokenizer(raw)
	if err != nil {
		t.Fatalf("ParseTokenizer: %v", err)
	}
	return tok
}

func TestConcurrentCompletionIDs(t *testing.T) {
	servers := [2]batchServer{}
	const requests = 256
	var wg sync.WaitGroup
	start := make(chan struct{})
	ids := make([]string, requests)
	for i := range requests {
		wg.Go(func() {
			<-start
			ids[i] = servers[i%len(servers)].nextReqID()
		})
	}
	close(start)
	wg.Wait()
	seen := make(map[string]bool, requests)
	for i, id := range ids {
		if !strings.HasPrefix(id, "cmpl-") || seen[id] {
			t.Errorf("request %d: invalid or duplicate completion ID %q", i, id)
		}
		seen[id] = true
	}
}

func TestHandleCompletionsSSEAndBatching(t *testing.T) {
	stepper := &mockStepper{}
	srv := newBatchServer(stepper, testTokenizer(t), "test-qwen35", 8, 64)
	go srv.loop()

	ts := httptest.NewServer(http.HandlerFunc(srv.handleCompletions))
	defer ts.Close()

	// 1. SSE streaming test.
	body := `{"model":"test-qwen35","prompt":"Hi","max_tokens":4,"stream":true}`
	resp, err := http.Post(ts.URL, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	var chunks []string
	var streamID string
	var sawDone bool
	var finishReason string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var ch streamChunk
		if err := json.Unmarshal([]byte(payload), &ch); err != nil {
			t.Fatalf("unmarshal chunk %q: %v", payload, err)
		}
		if !strings.HasPrefix(ch.ID, "cmpl-") || (streamID != "" && streamID != ch.ID) {
			t.Fatalf("unexpected chunk ID %q, previous %q", ch.ID, streamID)
		}
		streamID = ch.ID
		if len(ch.Choices) != 1 {
			t.Fatalf("expected 1 choice, got %d", len(ch.Choices))
		}
		chunks = append(chunks, ch.Choices[0].Text)
		if ch.Choices[0].FinishReason != nil {
			finishReason = *ch.Choices[0].FinishReason
		}
	}
	if !sawDone {
		t.Fatalf("missing [DONE] SSE terminator")
	}
	if got := strings.Join(chunks, ""); got != "aaaa" {
		t.Fatalf("streamed text = %q, want %q", got, "aaaa")
	}
	if finishReason != "length" {
		t.Fatalf("finish_reason = %q, want length", finishReason)
	}

	// 2. Concurrent C=8 batching test (verifies coalesced B>1 batching).
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			reqBody := []byte(`{"model":"test-qwen35","prompt":"Hi","max_tokens":6,"stream":false}`)
			r, err := http.Post(ts.URL, "application/json", bytes.NewReader(reqBody))
			if err != nil {
				t.Errorf("POST batch: %v", err)
				return
			}
			defer r.Body.Close()
			var cr completionResponse
			if err := json.NewDecoder(r.Body).Decode(&cr); err != nil {
				t.Errorf("decode response: %v", err)
				return
			}
			if len(cr.Choices) != 1 || cr.Choices[0].Text != "aaaaaa" {
				t.Errorf("unexpected response: %+v", cr)
			}
		}()
	}
	wg.Wait()
	if maxB := stepper.maxObservedBatch.Load(); maxB < 2 {
		t.Fatalf("maxObservedBatch = %d, expected batched execution (>1)", maxB)
	}
}

func TestHandleCompletionsSSEStopTokenHygiene(t *testing.T) {
	// Emit <|im_end|> on decode step pos=2 so 2 normal tokens ("aa") are emitted
	// and <|im_end|> must NOT appear in SSE chunks.
	stepper := &mockStepper{emitEOSOnStep: 2}
	srv := newBatchServer(stepper, testTokenizer(t), "test-qwen35", 4, 64)
	go srv.loop()

	ts := httptest.NewServer(http.HandlerFunc(srv.handleCompletions))
	defer ts.Close()

	body := `{"model":"test-qwen35","prompt":"Hi","max_tokens":10,"stream":true}`
	resp, err := http.Post(ts.URL, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer resp.Body.Close()

	var text strings.Builder
	var finishReason string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			continue
		}
		var ch streamChunk
		if err := json.Unmarshal([]byte(payload), &ch); err != nil {
			t.Fatalf("unmarshal chunk %q: %v", payload, err)
		}
		text.WriteString(ch.Choices[0].Text)
		if ch.Choices[0].FinishReason != nil {
			finishReason = *ch.Choices[0].FinishReason
		}
	}
	if strings.Contains(text.String(), "<|im_end|>") {
		t.Fatalf("stop token leaked into SSE output: %q", text.String())
	}
	if text.String() != "aa" || finishReason != "stop" {
		t.Fatalf("got text=%q finish_reason=%q, want text=\"aa\" finish_reason=\"stop\"", text.String(), finishReason)
	}
}

func TestExactReplayFlag(t *testing.T) {
	for _, tt := range []struct {
		name string
		args []string
		want bool
	}{
		{name: "default"},
		{name: "opt in", args: []string{"-exact-replay"}, want: true},
		{name: "explicit on", args: []string{"-exact-replay=true"}, want: true},
		{name: "explicit off", args: []string{"-exact-replay=false"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fs := flag.NewFlagSet(tt.name, flag.ContinueOnError)
			exactReplay := exactReplayFlag(fs)
			if err := fs.Parse(tt.args); err != nil {
				t.Fatal(err)
			}
			if *exactReplay != tt.want {
				t.Errorf("exact replay = %t, want %t", *exactReplay, tt.want)
			}
		})
	}
}

type mtpTestStep func(token, slot, position int32, pair bool) ([]int32, error)

func (f mtpTestStep) ForwardMTP(token, slot, position int32, pair bool) ([]int32, error) {
	return f(token, slot, position, pair)
}

func TestMTPServerStep(t *testing.T) {
	for _, tc := range []struct {
		name       string
		maxTokens  int
		maxSeq     int
		result     []int32
		wantPair   bool
		wantTokens string
		wantFinish string
		wantError  bool
	}{
		{"verified pair", 3, 64, []int32{1, 1}, true, "aa", "", false},
		{"EOS first", 3, 64, []int32{10, 1}, true, "", "stop", false},
		{"EOS second", 3, 64, []int32{1, 10}, true, "a", "stop", false},
		{"token budget", 1, 64, []int32{1}, false, "a", "length", false},
		{"sequence budget", 3, 4, []int32{1}, false, "a", "length", false},
		{"invalid pair", 1, 64, []int32{1, 1}, false, "", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newBatchServer(nil, testTokenizer(t), "test", 1, tc.maxSeq)
			srv.mtp = mtpTestStep(func(token, slot, position int32, pair bool) ([]int32, error) {
				if token != 1 || slot != 0 || position != 2 || pair != tc.wantPair {
					t.Fatalf("unexpected MTP call (%d, %d, %d, %t)", token, slot, position, pair)
				}
				return tc.result, nil
			})
			job := &pendingJob{maxTokens: tc.maxTokens, events: make(chan tokenEvent, 8)}
			slot := &activeSlot{slot: 0, lastTok: 1, pos: 2, job: job}
			slots := []*activeSlot{slot}
			srv.stepMTP(slots, slot)
			if slots[0] != nil {
				close(job.events)
			}
			var text, finish string
			var stepErr error
			for ev := range job.events {
				text += ev.delta
				if ev.done {
					finish = ev.finishReason
					stepErr = ev.err
				}
			}
			if text != tc.wantTokens || finish != tc.wantFinish || (stepErr != nil) != tc.wantError {
				t.Fatalf("response = %q, %q, %v, want %q, %q, error=%t",
					text, finish, stepErr, tc.wantTokens, tc.wantFinish, tc.wantError)
			}
		})
	}
}
