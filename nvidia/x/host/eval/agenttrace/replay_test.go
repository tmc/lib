package agenttrace

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"sync"
	"testing"
	"time"
)

// recorder is a Sender that records what it was sent.
type recorder struct {
	mu     sync.Mutex
	delay  time.Duration
	seq    int
	sent   []sentReq
	active map[string]int // in-flight requests per task
	peak   int            // most tasks with a request in flight at once
}

type sentReq struct {
	task, agent string
	index       int
	cycle       uint64
	warmup      bool
	tokens      []int
	maxTokens   int
	start, end  int       // sequence numbers
	at          time.Time // when the request was sent
}

func (r *recorder) Send(ctx context.Context, q *Request) (*Response, error) {
	r.mu.Lock()
	if r.active == nil {
		r.active = map[string]int{}
	}
	r.seq++
	s := sentReq{task: q.Task.ID, agent: q.Agent.ID, index: q.Index, cycle: q.Cycle, warmup: q.Warmup,
		tokens: append([]int(nil), q.Tokens...), maxTokens: q.MaxTokens, start: r.seq, at: time.Now()}
	r.active[q.Task.ID]++
	r.peak = max(r.peak, len(r.active))
	r.mu.Unlock()
	start := time.Now()
	if r.delay > 0 {
		select {
		case <-time.After(r.delay):
		case <-ctx.Done():
			r.finish(q.Task.ID)
			return nil, ctx.Err()
		}
	}
	r.mu.Lock()
	r.seq++
	s.end = r.seq
	r.sent = append(r.sent, s)
	r.mu.Unlock()
	r.finish(q.Task.ID)
	zero := 0
	return &Response{PromptTokens: len(q.Tokens), CachedTokens: &zero, CompletionTokens: q.MaxTokens, Start: start, FirstToken: time.Now()}, nil
}

func (r *recorder) finish(task string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.active[task]--; r.active[task] == 0 {
		delete(r.active, task)
	}
}

func (r *recorder) find(agent string, index int, warmup bool) *sentReq {
	for i := range r.sent {
		if s := &r.sent[i]; s.agent == agent && s.index == index && s.warmup == warmup {
			return s
		}
	}
	return nil
}

// TestSynthRoundTrip writes each synthetic shape, reads it back, replays
// it, and checks that every generate was sent once with exactly the tokens
// of the block ids the generator built, independent of how they were
// encoded as runs.
func TestSynthRoundTrip(t *testing.T) {
	for _, shape := range []Shape{DecodeHeavy, Dynamic, PrefillHeavy, LongSession} {
		t.Run(shape.String(), func(t *testing.T) {
			cfg := SynthConfig{Shape: shape, Tasks: 3, Seed: 1, BlockSize: 8}
			var buf bytes.Buffer
			if err := Generate(&buf, cfg); err != nil {
				t.Fatal(err)
			}
			var again bytes.Buffer
			Generate(&again, cfg)
			if !bytes.Equal(buf.Bytes(), again.Bytes()) {
				t.Fatal("Generate is not deterministic")
			}
			tasks, err := ReadAll(&buf)
			if err != nil {
				t.Fatal(err)
			}
			rec := &recorder{}
			res, err := Replay(context.Background(), tasks, rec, Options{Concurrency: 2, DelayScale: -1, Pool: testPool()})
			if err != nil {
				t.Fatal(err)
			}
			want := 0
			for _, s := range synthesize(cfg) {
				spec := &BlockSpec{Size: s.task.Metadata.BlockTokens.BlockSize, Seed: s.task.Metadata.BlockTokens.Seed}
				b, err := NewBlocks(spec, 0, testPool())
				if err != nil {
					t.Fatal(err)
				}
				for agent, prompts := range s.prompts {
					for k, ids := range prompts {
						want++
						var wantTokens []int
						for _, id := range ids {
							wantTokens = append(wantTokens, mustTokens(t, b, []Run{{id, 1}})...)
						}
						var got *sentReq
						for i := range rec.sent {
							if r := &rec.sent[i]; r.task == s.task.TraceID && r.agent == agent && r.index == k {
								if got != nil {
									t.Fatalf("%s/%s generate %d sent twice", r.task, agent, k)
								}
								got = r
							}
						}
						if got == nil {
							t.Fatalf("%s/%s generate %d not sent", s.task.TraceID, agent, k)
						}
						if !reflect.DeepEqual(got.tokens, wantTokens) {
							t.Errorf("%s/%s generate %d: replayed %d tokens differ from the recorded %d", s.task.TraceID, agent, k, len(got.tokens), len(wantTokens))
						}
					}
				}
			}
			if len(rec.sent) != want || len(res.Records) != want {
				t.Errorf("sent %d requests, recorded %d, want %d", len(rec.sent), len(res.Records), want)
			}
		})
	}
}

// cutTask is one agent with generates recorded at 0, 10, 20 and 30 s.
const cutTask = `{"schema_version": 2, "trace_id": "w", "events": [` +
	`{"type": "generate", "max_tokens": 8, "recorded_prompt_block_runs": [[0, 1]], "recorded_output_block_runs": [[90, 2]], "source_t_s": 0, "source_api_time_s": 1},` +
	`{"type": "wait", "seconds": 0.001, "actor": "tool"},` +
	`{"type": "generate", "max_tokens": 8, "recorded_prompt_block_runs": [[0, 2]], "recorded_output_block_runs": [[92, 2]], "source_t_s": 10, "source_api_time_s": 1},` +
	`{"type": "wait", "seconds": 0.001, "actor": "tool"},` +
	`{"type": "generate", "max_tokens": 8, "recorded_prompt_block_runs": [[0, 3]], "recorded_output_block_runs": [[94, 2]], "source_t_s": 20, "source_api_time_s": 1},` +
	`{"type": "wait", "seconds": 0.001, "actor": "tool"},` +
	`{"type": "generate", "max_tokens": 8, "recorded_prompt_block_runs": [[0, 4]], "recorded_output_block_runs": [[96, 2]], "source_t_s": 30, "source_api_time_s": 1}` +
	`], "metadata": {"block_tokens": ` + spec4 + `}}`

// TestWarmStartCut replays from a cut at 15 s: the generates before it
// are skipped, the last of them is re-sent as a one-token warmup, and the
// rest follow.
func TestWarmStartCut(t *testing.T) {
	task, err := ParseTask([]byte(cutTask))
	if err != nil {
		t.Fatal(err)
	}
	rec := &recorder{}
	var lc bytes.Buffer
	rp := &replay{opt: Options{Lifecycle: NewLifecycleWriter(&lc, "test", 1)}, send: rec, scale: 1}
	rp.reg, _ = NewRegistry(4)
	if err := rp.task(context.Background(), task, 0, 15, nil); err != nil {
		t.Fatal(err)
	}
	type got struct {
		index     int
		warmup    bool
		maxTokens int
	}
	var seq []got
	for _, s := range rec.sent {
		seq = append(seq, got{s.index, s.warmup, s.maxTokens})
	}
	want := []got{{1, true, 1}, {2, false, 8}, {3, false, 8}}
	if !reflect.DeepEqual(seq, want) {
		t.Errorf("sent %v, want %v", seq, want)
	}
	if w := rec.find("w", 1, true); w == nil || len(w.tokens) != 8 {
		t.Errorf("warmup prompt is not generate 1's: %+v", w)
	}
	evs, err := ReadLifecycle(&lc)
	if err != nil {
		t.Fatal(err)
	}
	s, err := ScoreLogs([][]LifecycleEvent{evs}, 0, 3600)
	if err != nil {
		t.Fatal(err)
	}
	if s.WarmupRequests != 1 || s.CompletedModelRequests != 2 || s.CompletedTraces != 1 {
		t.Errorf("score: warmup %d completed %d traces %d, want 1, 2, 1", s.WarmupRequests, s.CompletedModelRequests, s.CompletedTraces)
	}
}

// TestWarmStartCutAfterAll replays from a cut after every generate: no
// request is sent, not even a warmup.
func TestWarmStartCutAfterAll(t *testing.T) {
	task, _ := ParseTask([]byte(cutTask))
	rec := &recorder{}
	rp := &replay{send: rec, scale: 1}
	rp.reg, _ = NewRegistry(4)
	if err := rp.task(context.Background(), task, 0, 1000, nil); err != nil {
		t.Fatal(err)
	}
	if len(rec.sent) != 0 {
		t.Errorf("sent %d requests past the end of the trace", len(rec.sent))
	}
}

// depTask is agent a (a 50 ms wait, then two generates) and agent b (one
// generate) with one edge from a's first generate to b's.
func depTask(t *testing.T, when string) *Task {
	t.Helper()
	g := func(id int) string {
		return fmt.Sprintf(`{"type": "generate", "max_tokens": 1, "recorded_prompt_block_runs": [[%d, 1]], "recorded_output_block_runs": [[9, 1]]}`, id)
	}
	a := `{"schema_version": 2, "trace_id": "a", "events": [{"type": "wait", "seconds": 0.05}, ` + g(0) + `, ` + g(1) + `]}`
	b := `{"schema_version": 2, "trace_id": "b", "events": [` + g(2) + `]}`
	line := `{"schema_version": 3, "trace_id": "t", "traces": [` + a + `, ` + b + `], "dependencies": [{"before": {"trace_id": "a", "event_index": 1}, "after": {"trace_id": "b", "event_index": 0}, "when": "` + when + `"}], "metadata": {"block_tokens": ` + spec4 + `}}`
	task, err := ParseTask([]byte(line))
	if err != nil {
		t.Fatal(err)
	}
	return task
}

// TestDependencies checks that b's generate waits for a's first generate
// to complete ("complete"), or only for it to start ("start"), which is
// after a's 50ms wait. Each request takes 100ms.
func TestDependencies(t *testing.T) {
	for _, when := range []string{"complete", "start"} {
		t.Run(when, func(t *testing.T) {
			rec := &recorder{delay: 100 * time.Millisecond}
			start := time.Now()
			if _, err := Replay(context.Background(), []*Task{depTask(t, when)}, rec, Options{Concurrency: 1}); err != nil {
				t.Fatal(err)
			}
			a0, a1, b0 := rec.find("a", 0, false), rec.find("a", 1, false), rec.find("b", 0, false)
			if a0 == nil || a1 == nil || b0 == nil {
				t.Fatalf("missing requests: %+v", rec.sent)
			}
			if b0.at.Sub(start) < 50*time.Millisecond {
				t.Errorf("b started %v after the replay, before a's 50ms wait ended", b0.at.Sub(start))
			}
			switch when {
			case "complete":
				if b0.start < a0.end {
					t.Errorf("b0 started (seq %d) before a0 completed (seq %d)", b0.start, a0.end)
				}
			case "start":
				// a0 takes 100ms; b0 need not wait for it.
				if d := b0.at.Sub(a0.at); d > 50*time.Millisecond {
					t.Errorf("b0 started %v after a0: it waited for a0 to complete", d)
				}
			}
		})
	}
}

// TestConcurrency checks that no more than Concurrency tasks run at once
// and that each task is admitted once without a duration.
func TestConcurrency(t *testing.T) {
	var tasks []*Task
	for i := range 5 {
		line := fmt.Sprintf(`{"schema_version": 2, "trace_id": "t%d", "events": [{"type": "generate", "max_tokens": 1, "recorded_prompt_token_ids": [%d]}], "metadata": {}}`, i, i)
		task, err := ParseTask([]byte(line))
		if err != nil {
			t.Fatal(err)
		}
		tasks = append(tasks, task)
	}
	rec := &recorder{delay: 30 * time.Millisecond}
	res, err := Replay(context.Background(), tasks, rec, Options{Concurrency: 2})
	if err != nil {
		t.Fatal(err)
	}
	if rec.peak != 2 || res.Admitted != 5 || len(rec.sent) != 5 {
		t.Errorf("peak %d admitted %d sent %d, want 2, 5, 5", rec.peak, res.Admitted, len(rec.sent))
	}
}

// TestCyclesGetFreshContent replays one task repeatedly for a duration:
// every admission is a new replay cycle with its own block content.
func TestCyclesGetFreshContent(t *testing.T) {
	task, _ := ParseTask([]byte(cutTask))
	rec := &recorder{delay: time.Millisecond}
	res, err := Replay(context.Background(), []*Task{task}, rec, Options{Concurrency: 1, DelayScale: -1, Duration: 500 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if res.Admitted < 3 {
		t.Fatalf("admitted %d tasks in 500ms, want at least 3", res.Admitted)
	}
	first := map[uint64][]int{}
	for _, s := range rec.sent {
		if s.index == 0 {
			first[s.cycle] = s.tokens
		}
	}
	if len(first) < 3 {
		t.Fatalf("cycles seen: %d", len(first))
	}
	if reflect.DeepEqual(first[0], first[1]) || reflect.DeepEqual(first[1], first[2]) {
		t.Error("two replay cycles sent the same block content")
	}
}

func TestDelay(t *testing.T) {
	rp := &replay{opt: Options{MaxToolDelay: 120, MaxUserDelay: 30}, scale: 0.5}
	for _, tt := range []struct {
		actor   string
		seconds float64
		want    float64
	}{
		{"tool", 180, 60},
		{"tool", 100, 50},
		{"user", 100, 15},
		{"other", 1000, 500},
	} {
		if got := rp.delay(&Event{Kind: KindWait, Seconds: tt.seconds, Actor: tt.actor}); got != tt.want {
			t.Errorf("delay(%s %v) = %v, want %v", tt.actor, tt.seconds, got, tt.want)
		}
	}
}

// TestMaxPromptTokens skips the generates whose prompt is too long.
func TestMaxPromptTokens(t *testing.T) {
	task, _ := ParseTask([]byte(cutTask))
	rec := &recorder{}
	res, err := Replay(context.Background(), []*Task{task}, rec, Options{Concurrency: 1, DelayScale: -1, MaxPromptTokens: 8})
	if err != nil {
		t.Fatal(err)
	}
	if len(rec.sent) != 2 || res.Skipped != 2 {
		t.Errorf("sent %d skipped %d, want 2, 2", len(rec.sent), res.Skipped)
	}
}

// TestIdealAtSendTime checks the live registry: a prompt is matched
// against what completed before it was sent.
func TestIdealAtSendTime(t *testing.T) {
	task, _ := ParseTask([]byte(cutTask))
	rec := &recorder{}
	res, err := Replay(context.Background(), []*Task{task}, rec, Options{Concurrency: 1, DelayScale: -1, PrefixBlock: 4})
	if err != nil {
		t.Fatal(err)
	}
	var ideal []int
	for _, r := range res.Records {
		ideal = append(ideal, r.Ideal)
	}
	// Prompts of 4, 8, 12, 16 tokens; each extends the last by a block.
	if want := []int{0, 4, 8, 12}; !reflect.DeepEqual(ideal, want) {
		t.Errorf("ideal = %v, want %v", ideal, want)
	}
	if u := res.Ideal(true); u.Prompt != 40 || u.Cached != 24 {
		t.Errorf("ideal reuse = %+v, want 24 of 40", u)
	}
}

// TestRecordID checks that a record's ID is its request's id in the
// lifecycle log, and that two replays of one trace give the same IDs.
func TestRecordID(t *testing.T) {
	var buf bytes.Buffer
	if err := Generate(&buf, SynthConfig{Shape: Dynamic, Tasks: 2, Seed: 1, BlockSize: 8}); err != nil {
		t.Fatal(err)
	}
	tasks, err := ReadAll(&buf)
	if err != nil {
		t.Fatal(err)
	}
	replay := func() (ids []string, logged map[string]bool) {
		var log bytes.Buffer
		lc := NewLifecycleWriter(&log, "run", 2)
		res, err := Replay(context.Background(), tasks, &recorder{}, Options{Concurrency: 2, DelayScale: -1, Pool: testPool(), Lifecycle: lc})
		if err != nil {
			t.Fatal(err)
		}
		logged = map[string]bool{}
		for _, line := range bytes.Split(bytes.TrimSpace(log.Bytes()), []byte("\n")) {
			var row struct {
				Event   string `json:"event"`
				Request struct {
					ID string `json:"experiment_request_id"`
				} `json:"request"`
			}
			if err := json.Unmarshal(line, &row); err != nil {
				t.Fatal(err)
			}
			if row.Event == "CLIENT_COMPLETE" {
				logged[row.Request.ID] = true
			}
		}
		for _, r := range res.Records {
			ids = append(ids, r.ID)
		}
		slices.Sort(ids)
		return ids, logged
	}
	a, logged := replay()
	b, _ := replay()
	if len(a) == 0 || !slices.Equal(a, b) {
		t.Fatalf("record IDs differ between replays:\n%v\n%v", a, b)
	}
	for i, id := range a {
		if !logged[id] {
			t.Errorf("record ID %q is not a CLIENT_COMPLETE request id", id)
		}
		if i > 0 && a[i-1] == id {
			t.Errorf("record ID %q repeats", id)
		}
	}
}
