package main

import (
	"fmt"
	"slices"
	"testing"
	"time"
)

// recordingTracer records the calls a stepTracer receives, and the
// events of the run around them, in order.
type recordingTracer struct{ log *[]string }

func (r recordingTracer) prefillBegin() { *r.log = append(*r.log, "trace prefill begin") }
func (r recordingTracer) prefillEnd(tokens int) {
	*r.log = append(*r.log, fmt.Sprintf("trace prefill end %d", tokens))
}
func (r recordingTracer) beginStep(step int) error {
	*r.log = append(*r.log, fmt.Sprintf("trace begin %d", step))
	return nil
}
func (r recordingTracer) endStep(step, pos int) error {
	*r.log = append(*r.log, fmt.Sprintf("trace end %d pos %d", step, pos))
	return nil
}

// TestEngineStepsTraceOnlyMeasuredRun runs -engine-step-times through
// runEngineSteps, as main does, and checks that the tracer sees nothing of
// the warmup request: its first call comes after the warmup ends, it sees
// one prefill and each measured decode step once, and the warmup's steps,
// which would otherwise reach the trace and stretch the session span back
// over the warmup, never reach it.
func TestEngineStepsTraceOnlyMeasuredRun(t *testing.T) {
	prompt := []int32{1, 2, 3}
	const steps = 5
	var log []string
	clock := time.Unix(0, 0)
	now := func() time.Time { clock = clock.Add(time.Millisecond); return clock }
	prefill := func(tok int32, pos int) (int32, error) {
		log = append(log, fmt.Sprintf("prefill pos %d", pos))
		return tok + 10, nil
	}
	decode := func(step int, tok int32, pos int) (int32, error) {
		log = append(log, fmt.Sprintf("decode %d", step))
		return tok + 1, nil
	}
	nop := func() error { return nil }
	warmed := func(ids []int32) { log = append(log, fmt.Sprintf("warmed %v", ids)) }
	var got []int32
	emit := func(tok int32) error { got = append(got, tok); return nil }

	packets, err := runEngineSteps(prompt, steps, 16, nop, nop, prefill, decode, recordingTracer{&log}, warmed, emit, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(packets) != steps || len(got) != steps {
		t.Fatalf("%d packets, %d tokens, want %d", len(packets), len(got), steps)
	}
	w := slices.IndexFunc(log, func(s string) bool { return len(s) > 6 && s[:6] == "warmed" })
	if w < 0 {
		t.Fatalf("warmup never finished: %q", log)
	}
	var traced []string
	for i, s := range log {
		if len(s) < 5 || s[:5] != "trace" {
			continue
		}
		if i < w {
			t.Errorf("tracer call %q during the warmup", s)
		}
		traced = append(traced, s)
	}
	want := []string{"trace prefill begin", "trace prefill end 3"}
	for step := range steps - 1 {
		want = append(want, fmt.Sprintf("trace begin %d", step), fmt.Sprintf("trace end %d pos %d", step, len(prompt)+step))
	}
	if !slices.Equal(traced, want) {
		t.Errorf("tracer saw\n\t%q\nwant\n\t%q", traced, want)
	}
}
