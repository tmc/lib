// Package limiter says why a kernel launch is slow and what to change.
//
// [Diagnose] reads one launch's hardware counters and PC sampling stall
// counts, an [Input], and returns a [Verdict]: the [Limiter] that bounds the
// launch (memory bandwidth, L2, issue, tensor pipe, latency, occupancy or
// barriers), the evidence for it against the device's measured ceilings, a
// confidence, and ranked [Action]s that could move it. [Collect] measures an
// Input on a GPU with the range profiler and PC sampling, and reports what
// measuring cost. [Compare] says which limiter moved between two candidate
// kernels, against the A/A noise of repeated verdicts.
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
package limiter
