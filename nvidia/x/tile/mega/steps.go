package mega

import (
	"fmt"
	"sync/atomic"
)

// A StepFunc runs one step's rows and writes one token per output row into
// tokens. It returns zero, or a cause code that ends the step and the loop.
type StepFunc func(in *Instruction, tokens []int32) uint32

// A StepLoop is the persistent kernel's step loop on the host: the
// interpreter the emitted CUDA poll loop has to agree with.
//
// One goroutine plays the kernel's polling thread. For each step from Base
// on it waits for the step's tag in the instruction ring, checking the
// abort word and the clock on every poll, runs the step, and publishes its
// completion. Every wait is bounded. A loop that sees a nonzero abort word
// exits with that word's code; a poll that passes PollBudgetNs, or a step
// that passes its instruction's budget, exits with [stepdesc.AbortDeadline]
// (the kernel bounds each of a step's waits; this model can only time the
// whole step once it returns);
// a slot holding a third step's tag, or a malformed record, exits with
// [stepdesc.AbortBadInstruction]. A [cudamega.InstructionStop] instruction
// ends the loop with no cause.
type StepLoop struct {
	// Instr and Done are the instruction and completion rings, as
	// [cudamega.NewInstructionRing] lays them out.
	Instr, Done []uint32
	// Abort is the abort word. The host may store a cause code into it at
	// any time; the loop stores its own exit cause into it if it is zero.
	Abort *uint32
	// Base is the first step.
	Base uint64
	// PollBudgetNs bounds each instruction wait, and each step whose
	// instruction carries no budget of its own. It must be nonzero.
	PollBudgetNs uint64
	// Now reads the device clock in nanoseconds, as %globaltimer does.
	Now func() uint64
	// Step runs one step.
	Step StepFunc
}

// A StepLoopResult says how a step loop ended.
type StepLoopResult struct {
	// Steps is the number of completion records the loop wrote. When a
	// step ends with a cause, its record is the last one and carries it.
	Steps uint64
	// Cause is zero for a loop that ended at a stop instruction, and
	// otherwise the cause it exited with, as left in the abort word.
	Cause uint32
	// Waiting is the step the loop was waiting for or running when it
	// exited.
	Waiting uint64
}

// Run runs the loop until it stops or exits with a cause.
func (l *StepLoop) Run() (StepLoopResult, error) {
	n := len(l.Instr) / InstructionWords
	if n == 0 || len(l.Instr) != n*InstructionWords || len(l.Done) != n*CompletionWords {
		return StepLoopResult{}, fmt.Errorf("cudamegacpu: step loop: rings of %d and %d words do not hold the same number of slots", len(l.Instr), len(l.Done))
	}
	if l.Abort == nil || l.Now == nil || l.Step == nil {
		return StepLoopResult{}, fmt.Errorf("cudamegacpu: step loop: nil abort word, clock or step")
	}
	if l.PollBudgetNs == 0 {
		return StepLoopResult{}, fmt.Errorf("cudamegacpu: step loop: zero poll budget")
	}
	exit := func(s, done uint64, cause uint32) (StepLoopResult, error) {
		atomic.CompareAndSwapUint32(l.Abort, 0, cause)
		return StepLoopResult{Steps: done, Cause: atomic.LoadUint32(l.Abort), Waiting: s}, nil
	}
	tokens := make([]int32, InstructionMaxRows)
	for s := l.Base; ; s++ {
		i := int(s % uint64(n))
		slot := l.Instr[i*InstructionWords : (i+1)*InstructionWords]
		want, prev := InstructionTag(s), InstructionTag(s-uint64(n))
		start := l.Now()
		for {
			if a := atomic.LoadUint32(l.Abort); a != 0 {
				return exit(s, s-l.Base, a)
			}
			tag := atomic.LoadUint32(&slot[InstrTag])
			if tag == want {
				break
			}
			if tag != prev {
				return exit(s, s-l.Base, AbortBadInstruction)
			}
			if l.Now()-start > l.PollBudgetNs {
				return exit(s, s-l.Base, AbortDeadline)
			}
		}
		in, err := DecodeInstruction(slot, s)
		if err != nil {
			return exit(s, s-l.Base, AbortBadInstruction)
		}
		if in.Abort != 0 {
			return exit(s, s-l.Base, in.Abort)
		}
		if in.Stop {
			return StepLoopResult{Steps: s - l.Base, Waiting: s}, nil
		}
		budget := in.BudgetNs
		if budget == 0 {
			budget = l.PollBudgetNs
		}
		start = l.Now()
		out := tokens[:len(in.Outputs)]
		cause := l.Step(&in, out)
		if cause == 0 && l.Now()-start > budget {
			cause = AbortDeadline
		}
		done := l.Done[i*CompletionWords : (i+1)*CompletionWords]
		c := Completion{StepID: s, Cause: cause}
		if cause == 0 {
			c.Tokens = out
		}
		if err := PutCompletion(done, c); err != nil {
			return StepLoopResult{}, fmt.Errorf("cudamegacpu: step loop: %w", err)
		}
		if cause != 0 {
			return exit(s, s-l.Base+1, cause)
		}
	}
}
