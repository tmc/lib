package stepdesc

import "fmt"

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

	// AbortDeadline means a bounded wait passed its deadline: in-kernel
	// waits measure %globaltimer, host waits the host's monotonic clock.
	// A step-instruction poll that found no instruction in time, a step
	// whose own wait passed the budget its instruction carried, and a
	// rank that had not acknowledged a step by the step's deadline all
	// raise it. Unlike [AbortSpinExhausted] it is a time in nanoseconds,
	// not a poll count.
	AbortDeadline = 7

	// AbortBadInstruction means a published step instruction could not be
	// run: its slot held another step's tag, or its version, step id or
	// counts were wrong.
	AbortBadInstruction = 8

	// Codes 9 to 13 are reserved for the KV cache.

	// Control-plane codes, raised by the planner of a rank group.

	// AbortStaleEpoch means a rank acknowledged a step under an older
	// membership epoch than the planner's.
	AbortStaleEpoch = 16
	// AbortBadDescriptor means a rank could not decode the step's
	// descriptor: its magic, version, size or checksum was wrong.
	AbortBadDescriptor = 17
	// AbortRankLost means a rank, or the tray holding it, left the group.
	AbortRankLost = 18
	// AbortShutdown means the planner stopped the group.
	AbortShutdown = 19
)

var abortNames = map[uint32]string{
	AbortNone:            "none",
	AbortHostRequest:     "host request",
	AbortBadLaunch:       "bad launch",
	AbortBadExtent:       "bad extent",
	AbortSpinExhausted:   "spin exhausted",
	AbortBadCompletion:   "bad completion",
	AbortStaleCompletion: "stale completion",
	AbortDeadline:        "deadline",
	AbortBadInstruction:  "bad instruction",
	AbortStaleEpoch:      "stale epoch",
	AbortBadDescriptor:   "bad descriptor",
	AbortRankLost:        "rank lost",
	AbortShutdown:        "shutdown",
}

// AbortName returns the name of the cause code c, or "cause c" for a code
// not in the table, such as one from a newer peer.
func AbortName(c uint32) string {
	if s, ok := abortNames[c]; ok {
		return s
	}
	return fmt.Sprintf("cause %d", c)
}
