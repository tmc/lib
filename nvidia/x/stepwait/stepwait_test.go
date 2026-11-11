package stepwait

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// waitCase is one wait, run by the Go twin here and by eg_wait_ge in
// emu_test.go, which must agree on want and abortAfter.
type waitCase struct {
	name       string
	word, want uint64
	abort      uint32 // the abort word before the wait
	noAbort    bool   // pass a nil abort word
	past       bool   // the deadline has passed at the first poll
	spinLimit  uint64
	wantCause  uint32
	abortAfter uint32 // the abort word after the wait
}

var waitCases = []waitCase{
	{name: "reached", word: 5, want: 5, wantCause: stepdesc.AbortNone},
	{name: "reached despite abort", word: 6, want: 5, abort: 42, wantCause: stepdesc.AbortNone, abortAfter: 42},
	{name: "reached past deadline", word: 5, want: 5, past: true, wantCause: stepdesc.AbortNone},
	{name: "abort", word: 4, want: 5, abort: 42, wantCause: 42, abortAfter: 42},
	{name: "abort before deadline", word: 4, want: 5, abort: 42, past: true, wantCause: 42, abortAfter: 42},
	{name: "deadline", word: 4, want: 5, past: true, wantCause: stepdesc.AbortDeadline, abortAfter: stepdesc.AbortDeadline},
	{name: "deadline nil abort", word: 4, want: 5, noAbort: true, past: true, wantCause: stepdesc.AbortDeadline},
	{name: "spin limit", word: 4, want: 5, spinLimit: 3, wantCause: stepdesc.AbortSpinExhausted, abortAfter: stepdesc.AbortSpinExhausted},
	{name: "deadline before spin limit", word: 4, want: 5, past: true, spinLimit: 1, wantCause: stepdesc.AbortDeadline, abortAfter: stepdesc.AbortDeadline},
	{name: "high word", word: 1<<32 | 1, want: 1<<32 | 2, spinLimit: 2, wantCause: stepdesc.AbortSpinExhausted, abortAfter: stepdesc.AbortSpinExhausted},
}

func TestWaitGE(t *testing.T) {
	for _, tt := range waitCases {
		t.Run(tt.name, func(t *testing.T) {
			abort := tt.abort
			ap := &abort
			if tt.noAbort {
				ap = nil
			}
			deadline := time.Now().Add(time.Minute)
			if tt.past {
				deadline = time.Time{}
			}
			polls := uint64(0)
			got := WaitGE(func() uint64 { polls++; return tt.word }, tt.want, deadline, ap, tt.spinLimit)
			// Every case ends at its first poll, but for a spin limit.
			wantPolls := uint64(1)
			if tt.wantCause == stepdesc.AbortSpinExhausted {
				wantPolls = tt.spinLimit
			}
			if polls != wantPolls {
				t.Errorf("%d polls, want %d", polls, wantPolls)
			}
			if got != tt.wantCause {
				t.Errorf("cause %s, want %s", stepdesc.AbortName(got), stepdesc.AbortName(tt.wantCause))
			}
			if abort != tt.abortAfter {
				t.Errorf("abort word %s after the wait, want %s", stepdesc.AbortName(abort), stepdesc.AbortName(tt.abortAfter))
			}
		})
	}
}

func TestWaitGESpinCount(t *testing.T) {
	for _, limit := range []uint64{1, 2, 7} {
		polls := uint64(0)
		var abort uint32
		WaitGE(func() uint64 { polls++; return 0 }, 1, time.Now().Add(time.Minute), &abort, limit)
		if polls != limit {
			t.Errorf("spin limit %d: %d polls", limit, polls)
		}
	}
}

func TestWaitGEDeadline(t *testing.T) {
	var abort uint32
	start := time.Now()
	got := WaitGE(func() uint64 { return 0 }, 1, start.Add(20*time.Millisecond), &abort, 0)
	if el := time.Since(start); got != stepdesc.AbortDeadline || el < 20*time.Millisecond {
		t.Errorf("cause %s after %v, want deadline after at least 20ms", stepdesc.AbortName(got), el)
	}
}

func TestWaitGEMidWait(t *testing.T) {
	for _, tt := range []struct {
		name string
		set  func(word *atomic.Uint64, abort *uint32)
		want uint32
	}{
		{"published", func(w *atomic.Uint64, _ *uint32) { w.Store(9) }, stepdesc.AbortNone},
		{"aborted", func(_ *atomic.Uint64, a *uint32) { Raise(a, 42) }, 42},
	} {
		var word atomic.Uint64
		var abort uint32
		go func() {
			time.Sleep(10 * time.Millisecond)
			tt.set(&word, &abort)
		}()
		if got := WaitGE(word.Load, 9, time.Now().Add(time.Minute), &abort, 0); got != tt.want {
			t.Errorf("%s: cause %s, want %s", tt.name, stepdesc.AbortName(got), stepdesc.AbortName(tt.want))
		}
	}
}

func TestRaise(t *testing.T) {
	var abort uint32
	if got := Raise(&abort, 7); got != 7 || abort != 7 {
		t.Errorf("first Raise = %d, word %d; want 7, 7", got, abort)
	}
	if got := Raise(&abort, 9); got != 7 || abort != 7 {
		t.Errorf("second Raise = %d, word %d; want 7, 7", got, abort)
	}
	if got := Raise(nil, 9); got != 9 {
		t.Errorf("Raise(nil, 9) = %d", got)
	}
}
