package stepdesc

// Cause codes are the values of an abort word: the one word a host, a
// planner and a persistent kernel each write to stop a run, and the host
// reads to learn why it stopped. Zero means no abort. They are the codes
// [Header.Abort] carries and the codes cudamega's generated workers store
// with atomicCAS(abort_code, 0, cause), so the first cause wins. They are
// untyped so that they serve as int, uint32 or a kernel's unsigned alike.
const (
	AbortNone        = 0
	AbortHostRequest = 1 // the host wrote a nonzero code before or during the launch
	AbortBadLaunch   = 2 // the launch geometry is not the one the source was generated for
	AbortBadExtent   = 3 // n or epoch is zero, or n exceeds the declared bound
	// AbortSpinExhausted means a CTA polled a dependency's completion word
	// more times than the compiled-in bound allows and gave up.
	//
	// The bound is in the kernel, not in the harness, because an external
	// timeout cannot stop a CTA that will not yield: killing the host process
	// leaves the grid resident. This code is distinguishable from the others
	// so that a run which hit the bound is never read as a run that
	// completed.
	AbortSpinExhausted = 4

	// AbortBadCompletion means a dependency reports more completed CTAs
	// than its ownership permits. Such a count cannot publish valid output.
	AbortBadCompletion = 5

	// AbortStaleCompletion means a task's completion slot was nonzero at
	// worker entry. It is distinct from a count exceeding its owner width.
	AbortStaleCompletion = 6

	// AbortDeadline means a bounded wait outlived its %globaltimer
	// budget: a step-instruction poll found no instruction in time, or a
	// step's own wait passed the budget its instruction carried. Unlike
	// [AbortSpinExhausted] it is a time in nanoseconds of device clock.
	AbortDeadline = 7

	// AbortBadInstruction means a published step instruction could not be
	// run: its slot held another step's tag, or its version, step id or
	// counts were wrong.
	AbortBadInstruction = 8
)
