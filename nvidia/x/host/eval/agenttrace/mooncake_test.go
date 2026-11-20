package agenttrace

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"
)

// mooncakeSample is shaped like the rows of the FAST'25 traces.
const mooncakeSample = `{"timestamp": 1000, "input_length": 1100, "output_length": 5, "hash_ids": [0, 1, 2]}
{"timestamp": 1000, "input_length": 600, "output_length": 3, "hash_ids": [0, 7]}

{"timestamp": 1300, "input_length": 1536, "output_length": 2, "hash_ids": [0, 1, 9]}
`

func TestReadMooncake(t *testing.T) {
	task, err := ReadMooncake(strings.NewReader(mooncakeSample), 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(task.Agents) != 3 {
		t.Fatalf("%d agents, want 3", len(task.Agents))
	}
	for i, want := range []struct {
		wait   float64
		runs   []Run
		len    int
		maxTok int
	}{
		{0, []Run{{0, 3}}, 1100, 5},
		{0, []Run{{0, 1}, {7, 1}}, 600, 3},
		{0.3, []Run{{0, 2}, {9, 1}}, 1536, 2},
	} {
		ev := task.Agents[i].Events
		if len(ev) != 2 || ev[0].Kind != KindWait || ev[1].Kind != KindGenerate {
			t.Fatalf("agent %d: events %+v", i, ev)
		}
		g := ev[1]
		if ev[0].Seconds != want.wait || g.SourceT != want.wait || !slices.Equal(g.PromptRuns, want.runs) || g.PromptLen != want.len || g.MaxTokens != want.maxTok {
			t.Errorf("agent %d: wait %v, generate %+v; want %+v", i, ev[0].Seconds, g, want)
		}
	}
	if task, err = ReadMooncake(strings.NewReader(mooncakeSample), 2, 1); err != nil || len(task.Agents) != 2 {
		t.Errorf("first 2: %v agents, %v", len(task.Agents), err)
	}
	for _, bad := range []string{
		`{"timestamp": 0, "input_length": 1025, "output_length": 1, "hash_ids": [0, 1]}`,
		`{"timestamp": 0, "input_length": 512, "output_length": 1, "hash_ids": [0, 1]}`,
		`{"timestamp": 0, "input_length": 10, "output_length": 0, "hash_ids": [0]}`,
		`{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": []}`,
		`{"timestamp": 5, "input_length": 10, "output_length": 1, "hash_ids": [0]}` + "\n" + `{"timestamp": 4, "input_length": 10, "output_length": 1, "hash_ids": [0]}`,
		`{"timestamp": 0, "input_length": "x"}`,
		``,
	} {
		if _, err := ReadMooncake(strings.NewReader(bad), 0, 1); err == nil {
			t.Errorf("ReadMooncake(%q): no error", bad)
		}
	}
}

// TestReplayMooncake checks that a replay sends each request at its
// arrival, cut to its input length at the replay's block size, with
// shared hash ids expanding to shared tokens.
func TestReplayMooncake(t *testing.T) {
	task, err := ReadMooncake(strings.NewReader(mooncakeSample), 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	pool := make([]int, 100)
	for i := range pool {
		pool[i] = 1000 + i
	}
	rec := &recorder{delay: 50 * time.Millisecond}
	start := time.Now()
	if _, err := Replay(context.Background(), []*Task{task}, rec, Options{Concurrency: 1, Pool: pool, TokensPerBlock: 64, DelayScale: 1}); err != nil {
		t.Fatal(err)
	}
	if len(rec.sent) != 3 {
		t.Fatalf("%d requests sent, want 3", len(rec.sent))
	}
	by := map[string]sentReq{}
	for _, s := range rec.sent {
		by[s.agent] = s
	}
	a, b, c := by["req-1"], by["req-2"], by["req-4"]
	// 1100 of 1536 tokens at 512 per block is 138 of 192 at 64, rounded up.
	if len(a.tokens) != 138 || len(b.tokens) != 75 || len(c.tokens) != 192 {
		t.Errorf("prompt lengths %d, %d, %d; want 138, 75, 192", len(a.tokens), len(b.tokens), len(c.tokens))
	}
	if !slices.Equal(a.tokens[:128], c.tokens[:128]) || !slices.Equal(a.tokens[:64], b.tokens[:64]) || slices.Equal(a.tokens[64:75], b.tokens[64:75]) {
		t.Error("prompts do not share exactly the blocks their hash ids share")
	}
	// The first two arrive together, though the replay has one slot and
	// each request takes 50ms; the third arrives 300ms in.
	if d := b.at.Sub(a.at).Abs(); d > 30*time.Millisecond {
		t.Errorf("simultaneous arrivals sent %v apart", d)
	}
	if d := c.at.Sub(start); d < 300*time.Millisecond || d > 450*time.Millisecond {
		t.Errorf("third request sent %v after the start, want 300ms", d)
	}
}
