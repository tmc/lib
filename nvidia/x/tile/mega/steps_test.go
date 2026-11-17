package mega

import (
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// echo returns each output row's token plus one.
func echo(in *Instruction, tokens []int32) uint32 {
	for i, o := range in.Outputs {
		tokens[i] = in.Rows[o].Token + 1
	}
	return 0
}

// wallClock reads monotonic wall time, standing in for %globaltimer.
func wallClock() func() uint64 {
	t0 := time.Now()
	return func() uint64 { return uint64(time.Since(t0)) }
}

func newRings(t *testing.T, slots int, base uint64) (*InstructionRing, []uint32, []uint32) {
	t.Helper()
	instr := make([]uint32, slots*InstructionWords)
	done := make([]uint32, slots*CompletionWords)
	r, err := NewInstructionRing(instr, done, base)
	if err != nil {
		t.Fatal(err)
	}
	return r, instr, done
}

// runLoop runs l on its own goroutine and fails the test, instead of
// hanging it, if the loop has not exited after limit.
func runLoop(t *testing.T, l *StepLoop, limit time.Duration) StepLoopResult {
	t.Helper()
	type ret struct {
		res StepLoopResult
		err error
	}
	ch := make(chan ret, 1)
	go func() {
		res, err := l.Run()
		ch <- ret{res, err}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			t.Fatal(r.err)
		}
		return r.res
	case <-time.After(limit):
		// The loop goroutine is left running; the abort word stops it.
		atomic.StoreUint32(l.Abort, AbortHostRequest)
		t.Fatalf("step loop did not exit within %v", limit)
		return StepLoopResult{}
	}
}

func instruction(s uint64, tokens ...int32) *Instruction {
	// The budget is generous so that a loaded host does not turn a slow
	// step into AbortDeadline; tests of the budget set their own.
	in := &Instruction{StepID: s, Epoch: 1, BudgetNs: uint64(time.Minute)}
	for i, tok := range tokens {
		in.Rows = append(in.Rows, Row{Token: tok, Pos: int32(s), Slot: int32(i), Seq: uint32(i)})
		in.Outputs = append(in.Outputs, uint32(i))
	}
	return in
}

// publish publishes in, polling completions into got while the ring is full.
func publish(r *InstructionRing, in *Instruction, got *[]Completion) error {
	deadline := time.Now().Add(5 * time.Second)
	for {
		err := r.Publish(in)
		if !errors.Is(err, ErrRingFull) {
			return err
		}
		if c, ok := r.Poll(); ok {
			*got = append(*got, c)
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("ring stayed full publishing step %d", in.StepID)
		}
	}
}

func TestStepLoopRunsPublishedSteps(t *testing.T) {
	const steps = 9
	for _, base := range []uint64{0, 1<<32 - 3} {
		r, instr, done := newRings(t, 2, base)
		var abort uint32
		l := &StepLoop{Instr: instr, Done: done, Abort: &abort, Base: base,
			PollBudgetNs: uint64(5 * time.Second), Now: wallClock(), Step: echo}
		var got []Completion
		hostDone := make(chan struct{})
		go func() {
			defer close(hostDone)
			for s := base; s <= base+steps; s++ {
				in := instruction(s, int32(s), int32(s)+100)
				if s == base+steps {
					in = &Instruction{StepID: s, Stop: true}
				}
				if err := publish(r, in, &got); err != nil {
					t.Error(err)
					atomic.StoreUint32(&abort, AbortHostRequest)
					return
				}
			}
		}()
		res := runLoop(t, l, 10*time.Second)
		<-hostDone
		for {
			c, ok := r.Poll()
			if !ok {
				break
			}
			got = append(got, c)
		}
		if res.Cause != 0 || res.Steps != steps || res.Waiting != base+steps {
			t.Fatalf("base %d: loop ended %+v, want %d steps, no cause, at the stop", base, res, steps)
		}
		if len(got) != steps {
			t.Fatalf("base %d: %d completions, want %d", base, len(got), steps)
		}
		for i, c := range got {
			s := base + uint64(i)
			if c.StepID != s || c.Cause != 0 || len(c.Tokens) != 2 || c.Tokens[0] != int32(s)+1 || c.Tokens[1] != int32(s)+101 {
				t.Errorf("base %d: completion %d = %+v, want step %d tokens [%d %d]", base, i, c, s, int32(s)+1, int32(s)+101)
			}
		}
	}
}

// TestStepLoopNeverPublished is the bounded-wait test: with no instruction
// ever published the loop must exit with AbortDeadline within its budget,
// not wait for one.
func TestStepLoopNeverPublished(t *testing.T) {
	t.Run("counted clock", func(t *testing.T) {
		_, instr, done := newRings(t, 4, 7)
		var abort uint32
		clk := sys.NewVirtualClock(time.Microsecond)
		l := &StepLoop{Instr: instr, Done: done, Abort: &abort, Base: 7,
			PollBudgetNs: 1_000_000, Now: clk.Now, Step: echo}
		res := runLoop(t, l, 5*time.Second)
		if res.Cause != AbortDeadline || res.Steps != 0 || res.Waiting != 7 {
			t.Fatalf("loop ended %+v, want AbortDeadline (%d) waiting for step 7", res, AbortDeadline)
		}
		if abort != AbortDeadline {
			t.Errorf("abort word %d, want %d", abort, AbortDeadline)
		}
		// 1 ms at 1 us per read: the start read plus 1001 polls.
		if reads := clk.Elapsed() / clk.Step(); reads < 1000 || reads > 1003 {
			t.Errorf("%d clock reads, want about 1001", reads)
		}
	})
	t.Run("wall clock", func(t *testing.T) {
		_, instr, done := newRings(t, 1, 0)
		var abort uint32
		const budget = 20 * time.Millisecond
		l := &StepLoop{Instr: instr, Done: done, Abort: &abort,
			PollBudgetNs: uint64(budget), Now: wallClock(), Step: echo}
		t0 := time.Now()
		res := runLoop(t, l, 5*time.Second)
		elapsed := time.Since(t0)
		if res.Cause != AbortDeadline {
			t.Fatalf("loop ended %+v, want AbortDeadline", res)
		}
		if elapsed < budget || elapsed > budget+time.Second {
			t.Errorf("loop exited after %v, want within a second past its %v budget", elapsed, budget)
		}
	})
}

// TestStepLoopAbortMidRun stores the abort word while the loop waits for
// its fourth step. The budget is far longer than the test allows, so a loop
// that ignored the abort word would fail by timing out, not by deadline.
func TestStepLoopAbortMidRun(t *testing.T) {
	r, instr, done := newRings(t, 4, 0)
	var abort uint32
	l := &StepLoop{Instr: instr, Done: done, Abort: &abort,
		PollBudgetNs: uint64(time.Hour), Now: wallClock(), Step: echo}
	var got []Completion
	for s := range uint64(3) {
		if err := publish(r, instruction(s, int32(s)), &got); err != nil {
			t.Fatal(err)
		}
	}
	go func() {
		for len(got) < 3 {
			if c, ok := r.Poll(); ok {
				got = append(got, c)
			}
		}
		atomic.StoreUint32(&abort, AbortHostRequest)
	}()
	res := runLoop(t, l, 5*time.Second)
	if res.Cause != AbortHostRequest || res.Steps != 3 || res.Waiting != 3 {
		t.Fatalf("loop ended %+v, want AbortHostRequest (%d) after 3 steps, waiting for step 3", res, AbortHostRequest)
	}
}

func TestStepLoopCauses(t *testing.T) {
	overrun := func(in *Instruction, tokens []int32) uint32 {
		time.Sleep(2 * time.Millisecond)
		return echo(in, tokens)
	}
	tests := []struct {
		name   string
		write  func(r *InstructionRing, instr []uint32)
		step   StepFunc
		cause  uint32
		steps  uint64
		tokens int // tokens in the last completion
	}{
		{
			name: "planner abort",
			write: func(r *InstructionRing, _ []uint32) {
				in := instruction(0, 1)
				in.Abort = 42
				r.Publish(in)
			},
			cause: 42,
		},
		{
			name: "third tag",
			write: func(_ *InstructionRing, instr []uint32) {
				// Slot 0 of a two-slot ring holds step 0 or step -2; step 2 is neither.
				instr[InstrTag] = InstructionTag(2)
			},
			cause: AbortBadInstruction,
		},
		{
			name: "wrong step id",
			write: func(r *InstructionRing, instr []uint32) {
				r.Publish(instruction(0, 1))
				instr[InstrStepLo] = 2
			},
			cause: AbortBadInstruction,
		},
		{
			name: "wrong version",
			write: func(r *InstructionRing, instr []uint32) {
				r.Publish(instruction(0, 1))
				instr[InstrVersion] = 2
			},
			cause: AbortBadInstruction,
		},
		{
			name: "output past rows",
			write: func(r *InstructionRing, instr []uint32) {
				r.Publish(instruction(0, 1))
				instr[InstrOutBase] = 1
			},
			cause: AbortBadInstruction,
		},
		{
			name: "step cause",
			write: func(r *InstructionRing, _ []uint32) {
				r.Publish(instruction(0, 1))
			},
			step:  func(*Instruction, []int32) uint32 { return AbortSpinExhausted },
			cause: AbortSpinExhausted,
			steps: 1,
		},
		{
			name: "step overruns its budget",
			write: func(r *InstructionRing, _ []uint32) {
				in := instruction(0, 1)
				in.BudgetNs = uint64(time.Millisecond)
				r.Publish(in)
			},
			step:  overrun,
			cause: AbortDeadline,
			steps: 1,
		},
		{
			name: "step within its budget",
			write: func(r *InstructionRing, _ []uint32) {
				in := instruction(0, 1)
				in.BudgetNs = uint64(time.Minute)
				r.Publish(in)
				r.Publish(&Instruction{StepID: 1, Stop: true})
			},
			step:   overrun,
			steps:  1,
			tokens: 1,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, instr, done := newRings(t, 2, 0)
			tt.write(r, instr)
			step := tt.step
			if step == nil {
				step = echo
			}
			var abort uint32
			l := &StepLoop{Instr: instr, Done: done, Abort: &abort,
				PollBudgetNs: uint64(time.Hour), Now: wallClock(), Step: step}
			res := runLoop(t, l, 5*time.Second)
			if res.Cause != tt.cause || res.Steps != tt.steps {
				t.Fatalf("loop ended %+v, want cause %d after %d steps", res, tt.cause, tt.steps)
			}
			if tt.steps == 0 {
				return
			}
			c, ok := r.Poll()
			if !ok || c.Cause != tt.cause || len(c.Tokens) != tt.tokens {
				t.Fatalf("last completion %+v (%v), want cause %d with %d tokens", c, ok, tt.cause, tt.tokens)
			}
		})
	}
}
