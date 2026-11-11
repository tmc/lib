//go:build !tpu

package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/loadprofile"
)

// TestStepLogLoadProfile writes steps through the server's step logger and
// reads the file with loadprofile, so a renamed or dropped step log field
// that loadprofile reads fails here rather than as a silently empty
// profile.
func TestStepLogLoadProfile(t *testing.T) {
	name := filepath.Join(t.TempDir(), "run.steps.jsonl")
	l, err := newServeStepLogger(name)
	if err != nil {
		t.Fatal(err)
	}
	const t0 = int64(1_000_000_000)
	start := time.Unix(0, t0)
	recs := []serveStepRecord{
		{
			WallStartUnixNs: t0, WallEndUnixNs: t0 + 1e6, PromptRows: 12,
			PromptParts: []serveStepPromptPart{
				newServeStepPromptPart("a", 8, 0, 8, true, true, start.Add(-250*time.Microsecond), start),
				// b waited not at all: a recorded zero, not a missing wait.
				newServeStepPromptPart("b", 4, 0, 4, true, true, start, start),
			},
			EmittedTokens: []serveStepEmittedToken{{ReqID: "a", TokenIdx: 0}, {ReqID: "b", TokenIdx: 0}},
		},
		{
			WallStartUnixNs: t0 + 1e6, WallEndUnixNs: t0 + 2e6, DecodeRows: 1, DecodeReqIDs: []string{"a"},
			EmittedTokens: []serveStepEmittedToken{{ReqID: "a", TokenIdx: 1}},
		},
		{WallStartUnixNs: t0 + 2e6, WallEndUnixNs: t0 + 3e6},
	}
	for i := range recs {
		recs[i].StepID = l.nextStepID()
		l.finishStep(&recs[i])
	}
	if err := l.close(); err != nil {
		t.Fatal(err)
	}

	p, err := loadprofile.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	if p.Source.Records != 3 || p.Source.StartNs != t0 || p.Source.EndNs != t0+3e6 {
		t.Errorf("Source = %+v", p.Source)
	}
	if len(p.Requests) != 2 {
		t.Fatalf("Requests = %+v, want requests a and b", p.Requests)
	}
	q := p.Requests[0]
	if q.ID != "a" || !q.Arrival.Equal(time.Unix(0, t0-250e3)) || q.PromptTokens != 8 || q.OutputTokens != 2 || !q.Complete {
		t.Errorf("request = %+v, want a arriving 250us before step 1 with 8 prompt and 2 output tokens, complete", q)
	}
	if q := p.Requests[1]; q.ID != "b" || !q.Arrival.Equal(start) {
		t.Errorf("request = %+v, want b arriving at step 1", q)
	}
	for _, o := range p.Owed {
		switch {
		case o.Input == "queue_wait":
			t.Errorf("owed %s: %s; every first chunk records its wait", o.Input, o.Reason)
		case o.Input == "prefix_hit_rate" && !strings.Contains(o.Reason, "records prefix_matched_tokens"):
			t.Errorf("owed %s: %s; the log records prefix_matched_tokens", o.Input, o.Reason)
		}
	}
	if len(p.DecodeContexts) != 1 || p.DecodeContexts[0].Lo != 8 || p.DecodeContexts[0].Rows != 1 {
		t.Errorf("DecodeContexts = %v, want 1 row at context 9", p.DecodeContexts)
	}
	shapes := make(map[[2]int]int)
	for _, s := range p.Shapes {
		shapes[[2]int{s.DecodeRows, s.PromptRows}] = s.Steps
	}
	if shapes[[2]int{0, 12}] != 1 || shapes[[2]int{1, 0}] != 1 || shapes[[2]int{0, 0}] != 1 {
		t.Errorf("Shapes = %v", p.Shapes)
	}
}

func TestNewServeStepPromptPart(t *testing.T) {
	start := time.Unix(100, 0)
	tests := []struct {
		name                string
		startPos            int
		first               bool
		queuedAt, stepStart time.Time
		want                string // the JSON of the wait and match fields
	}{
		{"first", 0, true, start.Add(-1500 * time.Microsecond), start, `"queued_wait_us":1500,"prefix_matched_tokens":0`},
		{"no wait", 0, true, start, start, `"queued_wait_us":0,"prefix_matched_tokens":0`},
		{"clock skew", 0, true, start.Add(time.Second), start, `"queued_wait_us":0,"prefix_matched_tokens":0`},
		{"prefix hit", 64, true, start, start, `"queued_wait_us":0,"prefix_matched_tokens":64`},
		{"unknown submit", 64, true, time.Time{}, start, `"prefix_matched_tokens":64`},
		{"unknown step", 0, true, start, time.Time{}, `"prefix_matched_tokens":0`},
		{"later chunk", 64, false, start.Add(-time.Second), start, ``},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pt := newServeStepPromptPart("r", 128, tt.startPos, 32, tt.first, false, tt.queuedAt, tt.stepStart)
			b, err := json.Marshal(pt)
			if err != nil {
				t.Fatal(err)
			}
			got := string(b)
			_, got, _ = strings.Cut(got, `"rows":32`)
			got = strings.TrimPrefix(strings.TrimPrefix(strings.TrimSuffix(got, "}"), `,"first_chunk":true`), ",")
			if got != tt.want {
				t.Errorf("JSON %s: fields %s, want %s", b, got, tt.want)
			}
			if pt.StartPos != tt.startPos || pt.FirstChunk != tt.first || pt.PromptLen != 128 {
				t.Errorf("part = %+v", pt)
			}
		})
	}
}
