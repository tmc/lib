// Package stepwait provides the bounded waits that persistent kernels and
// their hosts use to wait for one another: a wait for a 64-bit word to
// reach a value, and an epoch-tagged grid barrier built on it. Every wait
// ends by a deadline, so no wait can outlast a peer that never arrives,
// and every early end is a cause code from [stepdesc] stored in an abort
// word, so the grid, the host and the planner all learn why the run
// stopped.
//
// [Header] returns the device code, CUDA C++ to paste ahead of a kernel:
//
//	eg_wait_ge(word, want, deadline_ns, abort, spin_limit) -> cause
//	eg_wait_ge<true>(...): the same with system-scope loads, for peer GPUs
//	eg_grid_barrier(slot, epoch, deadline_ns, abort, spin_limit) -> cause
//
// [WaitGE] is the host twin of eg_wait_ge, with the same order of checks
// and the same results, and [Raise] stores a cause the way both do: the
// first nonzero cause in an abort word wins.
//
// On the device the clock is %globaltimer; under cudahostemu it is the
// host's monotonic clock, and eg_grid_barrier keeps cudahostemu's check
// that a barrier's staged buffers are read only after it.
//
// [CheckWaits] scans CUDA source, such as a generated kernel's, for
// polling loops that read no clock and count no polls, and refuses them.
// The package's tests run the same scan over the kernels under nvidia and
// examples, and fail on any such loop that is not on a shrinking list of
// waits still to migrate.
package stepwait
