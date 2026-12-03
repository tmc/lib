// Package limiter says why a kernel launch is slow and what to change.
//
// [Diagnose] reads one launch's hardware counters and PC sampling stall
// counts, an [Input], and returns a [Verdict]: the [Limiter] that bounds the
// launch (memory bandwidth, L2, issue, tensor pipe, latency, occupancy or
// barriers), the evidence for it against the device's measured ceilings, a
// confidence, and ranked [Action]s that could move it. [Collect] measures an
// Input on a GPU with PC sampling and the range profiler, and reports what
// measuring cost; [CollectAll] does so for a set of kernels. [Compare] says
// which limiter moved between two candidate kernels, against the A/A noise
// of repeated verdicts.
//
// A search loop uses it like this:
//
//	in, err := limiter.Collect(dev, kernel, limiter.Options{})
//	v, err := limiter.Diagnose(*in)
//	if v.Limiter == limiter.MemoryBandwidth {
//		// try only rewrites that move fewer bytes
//	}
//
// Verdict field names, Limiter values, Evidence names and Action IDs are
// stable. Diagnose documents its thresholds.
//
// # Collect a kernel before running it under CUPTI
//
// CUPTI attaches to a process when PC sampling is first enabled or the
// profiler is initialized, which a range counter availability query does
// and so making a cuptix plan does. If the first launch of a kernel after
// that is outside a PC sampling session, CUPTI counts the samples of that
// kernel as non-user in every later session and returns no PC for it. If
// that launch is inside a session, later sessions attribute the kernel too,
// whatever ran between them. Launches before CUPTI attached do not count
// either way. Destroying the context and de-initializing the profiler do
// not detach CUPTI, and eager module loading changes none of this.
//
// Collect and CollectAll therefore run each kernel under PC sampling before
// they time it or count it, so they can be called any number of times, in
// any order, and after other users of the profiler. What they cannot
// sample is a kernel their caller launched, or collected range counters
// for, after CUPTI attached and before collecting it: then they return an
// error wrapping [ErrUnattributed], never an Input without stall counts.
// Collect such a kernel first, with every other kernel it must run beside
// in one CollectAll, or in a process of its own.
//
// This was measured on a GB10 with CUPTI 13.0.1. There cuptiFinalize did
// bring a lost kernel back, but it detaches every CUPTI client of the
// process, and a range collection after it crashed in one sequence tried,
// so this package does not call it.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package limiter
