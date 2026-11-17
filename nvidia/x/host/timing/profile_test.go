package timing

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// steps is a step log of four steps. Request a arrives 1ms before step 1
// and finishes in step 3; b, admitted after a, arrived 20ms before step 2,
// so before a, and is still decoding in step 4; c decodes in step 1 but
// its prompt ran before the log began.
const steps = `{"step_id":1,"wall_start_unix_ns":1000000000,"wall_end_unix_ns":1010000000,"decode_rows":1,"prompt_rows":5,"decode_req_ids":["c"],"prompt_parts":[{"req_id":"a","prompt_len":7,"first_chunk":true,"queued_wait_us":1000}],"emitted_tokens":[{"req_id":"a"},{"req_id":"c"}]}
{"step_id":2,"wall_start_unix_ns":1010000000,"wall_end_unix_ns":1020000000,"decode_rows":1,"prompt_rows":3,"decode_req_ids":["a"],"prompt_parts":[{"req_id":"b","prompt_len":6,"first_chunk":true,"queued_wait_us":20000},{"req_id":"z","prompt_len":9,"first_chunk":false}],"emitted_tokens":[{"req_id":"a"}]}
{"step_id":3,"wall_start_unix_ns":1020000000,"wall_end_unix_ns":1030000000,"decode_rows":1,"prompt_rows":0,"decode_req_ids":["a"],"emitted_tokens":[{"req_id":"a"}]}

{"step_id":4,"wall_start_unix_ns":1030000000,"wall_end_unix_ns":1040000000,"decode_rows":1,"prompt_rows":0,"decode_req_ids":["b"],"emitted_tokens":[{"req_id":"b"}]}
`

func TestRead(t *testing.T) {
	p, err := Read(strings.NewReader(steps))
	if err != nil {
		t.Fatal(err)
	}
	s := p.Source
	if s.Records != 4 || s.FirstStep != 1 || s.LastStep != 4 || s.StartNs != 1e9 || s.EndNs != 1.04e9 || s.Bytes != int64(len(steps)) || len(s.SHA256) != 64 {
		t.Errorf("Source = %+v", s)
	}
	want := []Request{
		{ID: "b", Arrival: time.Unix(0, 990000000).UTC(), PromptTokens: 6, OutputTokens: 1, Complete: false},
		{ID: "a", Arrival: time.Unix(0, 999000000).UTC(), PromptTokens: 7, OutputTokens: 3, Complete: true},
	}
	if len(p.Requests) != len(want) {
		t.Fatalf("Requests = %+v, want %+v", p.Requests, want)
	}
	for i := range want {
		if !p.Requests[i].Arrival.Equal(want[i].Arrival) || p.Requests[i].ID != want[i].ID || p.Requests[i].PromptTokens != want[i].PromptTokens || p.Requests[i].OutputTokens != want[i].OutputTokens || p.Requests[i].Complete != want[i].Complete {
			t.Errorf("Requests[%d] = %+v, want %+v", i, p.Requests[i], want[i])
		}
	}
	wantShapes := []LoadShape{{1, 0, 2}, {1, 3, 1}, {1, 5, 1}}
	if !equal(p.Shapes, wantShapes) {
		t.Errorf("Shapes = %v, want %v", p.Shapes, wantShapes)
	}
	// b decodes at context 6+0, a at 7+1 and 7+2.
	wantCtx := []ContextBucket{{4, 8, 1}, {8, 16, 2}}
	if !equal(p.DecodeContexts, wantCtx) || p.UnknownContextRows != 1 {
		t.Errorf("DecodeContexts = %v, unknown %d; want %v, unknown 1", p.DecodeContexts, p.UnknownContextRows, wantCtx)
	}
	if got, want := owedInputs(p), "prefix_hit_rate contention run_identity"; got != want {
		t.Errorf("Owed = %q, want %q", got, want)
	}
}

func TestReadOwed(t *testing.T) {
	const base = "prefix_hit_rate contention run_identity"
	tests := []struct {
		name, log, want string
		reason          string // in some owed reason, if set
	}{
		{"no arrivals", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"decode_rows":1,"decode_req_ids":["x"]}`, base + " arrivals decode_context", ""},
		{"no waits", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true}]}`, base + " queue_wait", "no first prompt chunk"},
		{"some waits", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true,"queued_wait_us":3},{"req_id":"b","prompt_len":4,"first_chunk":true},{"req_id":"c","prompt_len":4,"first_chunk":true}]}`, base + " queue_wait", "2 of 3 first prompt chunks"},
		{"none complete", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true,"queued_wait_us":0}],"emitted_tokens":[{"req_id":"a"}]}`, base + " output_tokens", ""},
		{"zero wait recorded", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true,"queued_wait_us":0}]}`, base, "does not record prefix-cache"},
		{"prefix recorded", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true,"queued_wait_us":0,"prefix_matched_tokens":0}]}`, base, "records prefix_matched_tokens"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := Read(strings.NewReader(tt.log))
			if err != nil {
				t.Fatal(err)
			}
			if got := owedInputs(p); got != tt.want {
				t.Errorf("Owed = %q, want %q", got, tt.want)
			}
			if tt.reason != "" && !slices.ContainsFunc(p.Owed, func(o Owed) bool { return strings.Contains(o.Reason, tt.reason) }) {
				t.Errorf("Owed = %+v, want a reason containing %q", p.Owed, tt.reason)
			}
		})
	}
}

func TestReadErrors(t *testing.T) {
	const ok = `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2}`
	tests := []struct {
		name, log, want string
	}{
		{"empty", "", "no step records"},
		{"blank", "\n\n", "no step records"},
		{"malformed", ok + "\n{", "line 2:"},
		{"no step id", `{"wall_start_unix_ns":1,"wall_end_unix_ns":2}`, "line 1: not a step record"},
		{"no start", `{"step_id":1,"wall_end_unix_ns":2}`, "line 1: not a step record"},
		{"no end", `{"step_id":1,"wall_start_unix_ns":1}`, "line 1: not a step record"},
		{"repeated step", ok + "\n" + ok, "line 2: step 1 appears twice"},
		{"two first chunks", `{"step_id":1,"wall_start_unix_ns":1,"wall_end_unix_ns":2,"prompt_parts":[{"req_id":"a","first_chunk":true},{"req_id":"a","first_chunk":true}]}`, "request a has two first prompt chunks"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Read(strings.NewReader(tt.log))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Read error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestReadFile(t *testing.T) {
	name := t.TempDir() + "/run.steps.jsonl"
	if err := os.WriteFile(name, []byte(steps), 0o666); err != nil {
		t.Fatal(err)
	}
	p, err := ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	if p.Source.Path != "run.steps.jsonl" {
		t.Errorf("Source.Path = %q, want the base name", p.Source.Path)
	}
	if _, err := ReadFile(name + ".missing"); err == nil {
		t.Error("ReadFile of a missing file succeeded")
	}
}

func TestIdentify(t *testing.T) {
	tests := []struct {
		name string
		run  LoadRun
		want string
	}{
		{"all", LoadRun{"c", "m", "d"}, "prefix_hit_rate contention"},
		{"no commit", LoadRun{"", "m", "d"}, "prefix_hit_rate contention run_identity"},
		{"no model", LoadRun{"c", "", "d"}, "prefix_hit_rate contention run_identity"},
		{"no device", LoadRun{"c", "m", ""}, "prefix_hit_rate contention run_identity"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := Read(strings.NewReader(steps))
			if err != nil {
				t.Fatal(err)
			}
			p.Identify(tt.run)
			if p.Run == nil || *p.Run != tt.run {
				t.Errorf("Run = %v, want %v", p.Run, tt.run)
			}
			if got := owedInputs(p); got != tt.want {
				t.Errorf("Owed = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestWindows(t *testing.T) {
	ms := func(n int64) time.Time { return time.Unix(0, n*1e6).UTC() }
	p := &LoadProfile{
		Source: Source{EndNs: 2500 * 1e6},
		Requests: []Request{
			{Arrival: ms(0), PromptTokens: 10, OutputTokens: 4, Complete: true},
			{Arrival: ms(999), PromptTokens: 20, OutputTokens: 100, Complete: false},
			{Arrival: ms(1000), PromptTokens: 30, OutputTokens: 8, Complete: true},
			{Arrival: ms(2100), PromptTokens: 40, OutputTokens: 8, Complete: true},
		},
	}
	got := p.Windows(time.Second)
	want := []Features{
		{Start: ms(0), End: ms(1000), Arrivals: 2, ArrivalRate: 2, PromptTokens: 15, OutputTokens: 4, Complete: 1},
		{Start: ms(1000), End: ms(2000), Arrivals: 1, ArrivalRate: 1, PromptTokens: 30, OutputTokens: 8, Complete: 1},
	}
	if len(got) != len(want) {
		t.Fatalf("Windows = %+v, want %+v", got, want)
	}
	for i := range want {
		if !got[i].Start.Equal(want[i].Start) || !got[i].End.Equal(want[i].End) || got[i].Arrivals != want[i].Arrivals || got[i].ArrivalRate != want[i].ArrivalRate || got[i].PromptTokens != want[i].PromptTokens || got[i].OutputTokens != want[i].OutputTokens || got[i].Complete != want[i].Complete {
			t.Errorf("Windows[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
	if w := p.Windows(0); w != nil {
		t.Errorf("Windows(0) = %v, want nil", w)
	}
	if w := (&LoadProfile{}).Windows(time.Second); w != nil {
		t.Errorf("Windows of no requests = %v, want nil", w)
	}
}

// testdata/lane58_l4_poisson_var.profile.json is the profile of the step
// log lane 58 recorded on an NVIDIA L4 on 2026-11-09 (poisson-var-ours-1:
// Poisson arrivals at 2.76, 8.91 and 17.87 req/s, concurrency 4, 16 and
// 64, run in sequence). The log is not committed; it was converted with
//
//	go run ./x/cmd/loadprofile -window 5s \
//		-commit e0fef4908+lane58 \
//		-model "unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c bf16" \
//		-device "NVIDIA L4, driver 580.178.04, CUDA 12.9" \
//		poisson-var-ours-1.steps.jsonl
//
// and source.sha256 is the hash of that log.

// TestLane58Profile checks the committed profile of a recorded L4 run
// against the workload it served, which was set by the load generator and
// not by this package: 3 phases of 4 warmup and 128 measured requests,
// prompts of 200 to 400 tokens plus BOS, outputs of 32 to 256 tokens.
func TestLane58Profile(t *testing.T) {
	b, err := os.ReadFile("testdata/lane58_l4_poisson_var.profile.json")
	if err != nil {
		t.Fatal(err)
	}
	var p LoadProfile
	if err := json.Unmarshal(b, &p); err != nil {
		t.Fatal(err)
	}
	if n := len(p.Requests); n != 3*(4+128) {
		t.Errorf("%d requests, want 396", n)
	}
	steps := 0
	for _, s := range p.Shapes {
		steps += s.Steps
	}
	if steps != p.Source.Records || p.Source.Records != int(p.Source.LastStep-p.Source.FirstStep+1) {
		t.Errorf("shapes cover %d steps; source has %d records over steps %d-%d", steps, p.Source.Records, p.Source.FirstStep, p.Source.LastStep)
	}
	complete := 0
	for _, q := range p.Requests {
		if q.PromptTokens < 201 || q.PromptTokens > 401 {
			t.Errorf("request %s: %d prompt tokens, outside [201, 401]", q.ID, q.PromptTokens)
		}
		if q.Complete {
			complete++
			if q.OutputTokens < 32 || q.OutputTokens > 256 {
				t.Errorf("request %s: %d output tokens, outside [32, 256]", q.ID, q.OutputTokens)
			}
		}
	}
	if complete < len(p.Requests)-64 {
		t.Errorf("%d of %d requests complete; at most 64 can be in flight at the end", complete, len(p.Requests))
	}
	if p.Run == nil || p.Run.Commit == "" || p.Run.Model == "" || p.Run.Device == "" || len(p.Source.SHA256) != 64 {
		t.Errorf("provenance incomplete: run %v source %+v", p.Run, p.Source)
	}
	if got, want := owedInputs(&p), "prefix_hit_rate contention"; got != want {
		t.Errorf("Owed = %q, want %q", got, want)
	}
}

func owedInputs(p *LoadProfile) string {
	var s []string
	for _, o := range p.Owed {
		s = append(s, o.Input)
	}
	return strings.Join(s, " ")
}

func equal[T comparable](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
