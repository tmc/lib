// Package hoststate samples how busy the host is, so that a timing result
// carries the state it was taken under and a measurement on a busy host
// fails instead of passing on noise.
//
// [Sample] reads the load averages, the CPU count and model, GOMAXPROCS and,
// on Linux, the number of runnable threads. Timing harnesses embed the
// [State] in their results. [RequireQuiet] fails a test, rather than
// skipping it, when the host's load per CPU is above a bound or cannot be
// read: a skip would read as a pass, and a pass on a busy host measured the
// other tenants.
package hoststate
