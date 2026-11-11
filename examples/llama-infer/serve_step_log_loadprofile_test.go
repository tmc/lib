//go:build !tpu

package main

import (
	"path/filepath"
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
	recs := []serveStepRecord{
		{
			WallStartUnixNs: t0, WallEndUnixNs: t0 + 1e6, PromptRows: 8,
			PromptParts:   []serveStepPromptPart{{ReqID: "a", PromptLen: 8, Rows: 8, FirstChunk: true, Finished: true, QueuedWaitUs: 250}},
			EmittedTokens: []serveStepEmittedToken{{ReqID: "a", TokenIdx: 0}},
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
	if len(p.Requests) != 1 {
		t.Fatalf("Requests = %+v, want request a", p.Requests)
	}
	q := p.Requests[0]
	if q.ID != "a" || !q.Arrival.Equal(time.Unix(0, t0-250e3)) || q.PromptTokens != 8 || q.OutputTokens != 2 || !q.Complete {
		t.Errorf("request = %+v, want a arriving 250us before step 1 with 8 prompt and 2 output tokens, complete", q)
	}
	if len(p.DecodeContexts) != 1 || p.DecodeContexts[0].Lo != 8 || p.DecodeContexts[0].Rows != 1 {
		t.Errorf("DecodeContexts = %v, want 1 row at context 9", p.DecodeContexts)
	}
	shapes := make(map[[2]int]int)
	for _, s := range p.Shapes {
		shapes[[2]int{s.DecodeRows, s.PromptRows}] = s.Steps
	}
	if shapes[[2]int{0, 8}] != 1 || shapes[[2]int{1, 0}] != 1 || shapes[[2]int{0, 0}] != 1 {
		t.Errorf("Shapes = %v", p.Shapes)
	}
}
