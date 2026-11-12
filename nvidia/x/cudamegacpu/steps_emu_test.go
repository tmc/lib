package cudamegacpu

import (
	"encoding/binary"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/stepdesc"
	"github.com/tmc/lib/nvidia/x/virtualclock"
)

// emuStepBody is the step body both arms run: each output's token plus
// one, except that with CAUSE_ON the step numbered CAUSE_AT returns
// cause 4, and a step
// flagged SLOW_FLAG spins 5 ms before returning.
const emuStepBody = `
__device__ unsigned cudamega_step(const unsigned *in, int *tokens) {
    if (threadIdx.x == 0u) {
        for (unsigned k = 0; k < in[CUDAMEGA_I_OUTPUTS]; ++k)
            tokens[k] = (int)in[CUDAMEGA_I_ROW_BASE + 4u * in[CUDAMEGA_I_OUT_BASE + k]] + 1;
        if (in[CUDAMEGA_I_FLAGS] & SLOW_FLAG) {
            const unsigned long long t0 = cudamega_now_ns();
            while (cudamega_now_ns() - t0 < 5000000ull) {}
        }
    }
    return CAUSE_ON && in[CUDAMEGA_I_STEP_LO] == CAUSE_AT ? 4u : 0u;
}
`

// emuStep is emuStepBody for StepLoop on clk.
func emuStep(clk *virtualclock.Clock, causeAt int64) StepFunc {
	return func(in *cudamega.Instruction, tokens []int32) uint32 {
		echo(in, tokens)
		if in.Flags&stepdesc.Trace != 0 {
			clk.Advance(5 * time.Millisecond)
		}
		if causeAt >= 0 && uint32(in.StepID) == uint32(causeAt) {
			return stepdesc.AbortSpinExhausted
		}
		return 0
	}
}

const emuLaunch = `
    const unsigned long long t0 = eg_emu_now_ns();
    std::thread host([&] { %s });
    eg_emu_launch(dim3(1), dim3(32), 0, cudamega_step_loop, instr, done, abort_word, %du, %dull, %dull);
    host.join();
    elapsed[0] = eg_emu_now_ns() - t0;
`

func words(b []byte) []uint32 {
	w := make([]uint32, len(b)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return w
}

func bytesOf(w []uint32) []byte {
	b := make([]byte, 0, 4*len(w))
	for _, v := range w {
		b = binary.LittleEndian.AppendUint32(b, v)
	}
	return b
}

type emuLoop struct {
	instr, done []uint32
	base        uint64
	pollBudget  time.Duration
	causeAt     int64  // -1 for none
	host        string // C++ run on a host thread during the launch

	// clockStep, if positive, runs the loop on cudahostemu's virtual
	// clock, which every read advances by clockStep.
	clockStep time.Duration
}

// runEmuStepLoop runs StepLoopSource with emuStepBody under cudahostemu
// and returns the completion ring, the abort word and the run time on the
// loop's clock.
func runEmuStepLoop(t *testing.T, l emuLoop) ([]uint32, uint32, time.Duration) {
	t.Helper()
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	ctx := testdeadline.Context(t)
	slots := len(l.instr) / cudamega.InstructionWords
	src := "#include <thread>\n" + cudamega.StepLoopSource() +
		fmt.Sprintf("#define CAUSE_ON %d\n#define CAUSE_AT %du\n#define SLOW_FLAG %du\n",
			min(l.causeAt+1, 1), uint32(max(l.causeAt, 0)), uint32(stepdesc.Trace)) + emuStepBody
	out, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf(emuLaunch, l.host, slots, l.base, uint64(l.pollBudget)),
		Buffers: []cudahostemu.Buffer{
			{Name: "instr", CType: "unsigned", Data: bytesOf(l.instr)},
			{Name: "done", CType: "unsigned", Data: bytesOf(l.done)},
			{Name: "abort_word", CType: "unsigned", Data: make([]byte, 4)},
			{Name: "elapsed", CType: "unsigned long long", Data: make([]byte, 8)},
		},
		Schedule: cudahostemu.Schedule{ClockStep: l.clockStep},
	})
	if err != nil {
		t.Fatalf("host emulation: %v", testdeadline.Err(ctx, err))
	}
	return words(out["done"]), binary.LittleEndian.Uint32(out["abort_word"]),
		time.Duration(binary.LittleEndian.Uint64(out["elapsed"]))
}

// drain returns every completion the ring can poll.
func drain(r *cudamega.InstructionRing) []cudamega.Completion {
	var cs []cudamega.Completion
	for {
		c, ok := r.Poll()
		if !ok {
			return cs
		}
		cs = append(cs, c)
	}
}

// TestStepLoopSourceAgreesWithStepLoop publishes the same steps into two
// rings and runs one through StepLoop and one through the emitted CUDA
// under cudahostemu. Both must end with the same cause and the same
// completions.
func TestStepLoopSourceAgreesWithStepLoop(t *testing.T) {
	const slots = 8
	const none = -1
	tests := []struct {
		name    string
		base    uint64
		causeAt int64
		write   func(r *cudamega.InstructionRing, instr []uint32, base uint64)
		cause   uint32
		steps   int
	}{
		{name: "steps then stop", causeAt: none, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			for s := b; s < b+4; s++ {
				r.Publish(instruction(s, int32(s), int32(s)*3))
			}
			r.Publish(&cudamega.Instruction{StepID: b + 4, Stop: true})
		}, steps: 4},
		{name: "near 2^32", base: 1<<32 - 3, causeAt: none, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			for s := b; s < b+5; s++ {
				r.Publish(instruction(s, int32(s)))
			}
			r.Publish(&cudamega.Instruction{StepID: b + 5, Stop: true})
		}, steps: 5},
		{name: "never published", causeAt: none, write: func(*cudamega.InstructionRing, []uint32, uint64) {},
			cause: stepdesc.AbortDeadline},
		{name: "runs out of steps", causeAt: none, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			r.Publish(instruction(b, 7))
		}, cause: stepdesc.AbortDeadline, steps: 1},
		{name: "planner abort", causeAt: none, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			in := instruction(b+1, 2)
			in.Abort = 42
			r.Publish(in)
		}, cause: 42, steps: 1},
		{name: "third tag", causeAt: none, write: func(r *cudamega.InstructionRing, instr []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			instr[1*cudamega.InstructionWords+cudamega.InstrTag] = cudamega.InstructionTag(b + 1 + slots)
		}, cause: stepdesc.AbortBadInstruction, steps: 1},
		{name: "wrong step id", causeAt: none, write: func(r *cudamega.InstructionRing, instr []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			instr[cudamega.InstrStepHi] = 1
		}, cause: stepdesc.AbortBadInstruction},
		{name: "reserved word", causeAt: none, write: func(r *cudamega.InstructionRing, instr []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			instr[cudamega.InstrControl+1] = 9
		}, cause: stepdesc.AbortBadInstruction},
		{name: "output past rows", causeAt: none, write: func(r *cudamega.InstructionRing, instr []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			instr[cudamega.InstrOutBase] = 1
		}, cause: stepdesc.AbortBadInstruction},
		{name: "step cause", causeAt: 2, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			for s := b; s < b+4; s++ {
				r.Publish(instruction(s, int32(s)))
			}
		}, cause: stepdesc.AbortSpinExhausted, steps: 3},
		{name: "step past its budget", causeAt: none, write: func(r *cudamega.InstructionRing, _ []uint32, b uint64) {
			r.Publish(instruction(b, 1))
			in := instruction(b+1, 2)
			in.BudgetNs = uint64(time.Millisecond)
			in.Flags = stepdesc.Trace
			r.Publish(in)
		}, cause: stepdesc.AbortDeadline, steps: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			arm := func() (*cudamega.InstructionRing, []uint32, []uint32) {
				r, instr, done := newRings(t, slots, tt.base)
				tt.write(r, instr, tt.base)
				return r, instr, done
			}
			// Both arms run on a virtual clock with the same step, so a
			// budget is a count of polls, not host time.
			const budget, step = 20 * time.Millisecond, time.Microsecond

			goRing, instr, done := arm()
			var abort uint32
			clk := virtualclock.New(step)
			l := &StepLoop{Instr: instr, Done: done, Abort: &abort, Base: tt.base,
				PollBudgetNs: uint64(budget), Now: clk.Now, Step: emuStep(clk, tt.causeAt)}
			res := runLoop(t, l, 10*time.Second)
			goDone := drain(goRing)

			emuRing, instr, done := arm()
			emuDoneWords, emuAbort, _ := runEmuStepLoop(t, emuLoop{instr: instr, done: done,
				base: tt.base, pollBudget: budget, causeAt: tt.causeAt, clockStep: step})
			copy(done, emuDoneWords)
			emuDone := drain(emuRing)

			if res.Cause != tt.cause || len(goDone) != tt.steps {
				t.Fatalf("StepLoop ended with cause %d after %d completions, want %d after %d", res.Cause, len(goDone), tt.cause, tt.steps)
			}
			if emuAbort != res.Cause {
				t.Errorf("emitted loop abort word %d, StepLoop cause %d", emuAbort, res.Cause)
			}
			if !reflect.DeepEqual(emuDone, goDone) {
				t.Errorf("emitted loop completions %+v, StepLoop %+v", emuDone, goDone)
			}
		})
	}
}

// TestStepLoopSourceAbortMidRun stores AbortHostRequest from a host thread
// once the emitted loop has completed step 1 and is waiting for step 2.
// The poll budget is an hour, so a loop that ignored the abort word would
// hold the run past the test's limit.
func TestStepLoopSourceAbortMidRun(t *testing.T) {
	t.Parallel()
	r, instr, done := newRings(t, 4, 0)
	for s := range uint64(2) {
		if err := r.Publish(instruction(s, int32(s))); err != nil {
			t.Fatal(err)
		}
	}
	host := fmt.Sprintf(`
        std::atomic_ref<unsigned> tag(done[1 * %d + %d]);
        while (tag.load() != 2u) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic_ref<unsigned>(*abort_word).store(1u);`, cudamega.CompletionWords, cudamega.DoneTag)
	got, abort, _ := runEmuStepLoop(t, emuLoop{instr: instr, done: done, pollBudget: time.Hour, causeAt: -1, host: host})
	copy(done, got)
	if abort != stepdesc.AbortHostRequest {
		t.Fatalf("abort word %d, want AbortHostRequest (%d)", abort, stepdesc.AbortHostRequest)
	}
	if cs := drain(r); len(cs) != 2 {
		t.Fatalf("%d completions, want 2", len(cs))
	}
}

// TestStepLoopSourceNeverPublishedWithinBudget times the emitted loop's
// bounded wait on the virtual clock: with nothing published it must exit
// with AbortDeadline just past its budget. The budget is an hour, which a
// loop on the host's clock would wait out; at 1s a read it is 3600 polls,
// and the exit must come within a few reads of it. Each emulated poll
// yields the host thread, so on a loaded host the run time grows with the
// number of polls, not with the budget.
func TestStepLoopSourceNeverPublishedWithinBudget(t *testing.T) {
	t.Parallel()
	_, instr, done := newRings(t, 2, 5)
	const budget, step = time.Hour, time.Second
	_, abort, elapsed := runEmuStepLoop(t, emuLoop{instr: instr, done: done, base: 5, pollBudget: budget, causeAt: -1, clockStep: step})
	if abort != stepdesc.AbortDeadline {
		t.Fatalf("abort word %d, want AbortDeadline (%d)", abort, stepdesc.AbortDeadline)
	}
	if elapsed <= budget || elapsed > budget+10*step {
		t.Errorf("loop exited after %v, want within 10 reads past its %v budget", elapsed, budget)
	}
}
