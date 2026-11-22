// Package racedet reports shared memory data races in CUDA kernels in one
// form, whichever engine found them.
//
// Three engines find races by happens-before:
//   - [hostemu.CheckHazards] runs a paired emulator source on host threads
//     ([FromHazard] converts its races);
//   - hostemu's detsched runs it on deterministic fibers ([FromDet]);
//   - the device engine records a [Trace] of a launch's shared memory
//     accesses and barriers.
//
// Each reports a [Race]: two accesses to the same shared memory bytes of
// one CTA, at least one a write, that no happens-before edge orders.
//
// A [Trace] is the device engine's record of one launch: every shared
// memory load and store and every bar.sync of each thread, in the order
// the device logged them. Its binary form is versioned; [Decode] refuses
// a trace that dropped events, since a race among the dropped events
// would go unseen.
//
// [Replay] checks a trace under detsched's rules: a fixed replay kernel,
// built through hostemu's public detsched API, makes each thread's
// accesses and barriers in program order, keeping the trace's order of
// accesses within each CTA. It covers shared memory and bar.sync 0 over
// the whole CTA, and refuses anything else. Replaying through detsched,
// not hazard.h, leaves cudahostemu.h untouched (design R3, for this
// subset); mbarrier traces would need hazard.h.
//
// [Instrument] is a ptxpass.Pass that inserts calls to a device runtime
// before every shared memory load and store and after every bar.sync 0:
// the off runtime does nothing, the trace runtime records a Trace.
//
// The shared Race type lives here, not in hostemu, until the
// integrator's ruling on where a cross-engine race type belongs (design
// §3.3, decided with w1-cudavet). hostemu's hazard.go and detsched.go are
// not edited: the converters live in this package.
package racedet
