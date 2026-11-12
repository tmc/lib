// Package kernelstat computes per-launch statistics of the kernels in a
// cudaprof capture, normalizes them by workload step, and measures each CUDA
// graph replay.
//
// [Kernels] totals a set of kernel records, usually the records inside one
// capture window (package window), by kernel name: launch count, summed
// duration, and the mean, median, minimum and maximum duration of one launch.
// Everything is exact integer nanoseconds except the mean, which is the exact
// quotient SumNanos / Launches. The median is the nearest-rank 50th
// percentile, the lower of the two middle values of an even count, so it is
// always a duration some launch had. For a fast kernel read the median: one
// preempted launch moves the mean more than most effects being measured.
//
// [Stat.PerStep] divides a kernel's launches and summed time by a step count
// the caller obtained from the workload: the graph replays in the window
// ([Replays]), the occurrences of an NVTX range, the launches of a marker
// kernel ([Count]), or a number the user supplied. PerStep.Whole reports
// whether the launch count is a multiple of the step count; when it is not,
// the kernel did not run the same number of times in every step and the
// quotient describes no step that ran.
//
// [Replays] measures each graph replay two ways, and they are different
// quantities. SpanNanos is the device span, first node start to last node
// end. KernelSumNanos adds up the node durations, so nodes that overlap on
// the device count more than once and the idle between nodes is not counted
// at all: the sum exceeds the span when nodes overlap and falls short of it
// when the device waits between them. A replay known only by its envelope
// (capture --graph-trace=graph) has a span and no nodes, and Resolved is
// false: its kernels appear in no per-kernel total.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package kernelstat
