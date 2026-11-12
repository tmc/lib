// Package cudagraph provides an experimental Go interface for building,
// capturing, instantiating, and launching CUDA Graphs.
//
// CUDA Graphs define dependency DAGs of kernel launches and memory copies once
// and replay the instantiated graph. Whether replay reduces launch overhead is
// workload- and device-dependent; this package does not promise a latency bound.
// Packages cudaplan, cudahotswap and cuptibench build on it, the serving
// examples in this repository replay their steps through it, and package
// cudasteprun measures a list of launches replayed as a graph against the
// same launches issued directly.
//
// # Stream Capture
//
// [Capture] records operations enqueued by its callback on the supplied stream.
// The caller must handle operation errors inside that callback; Capture accepts
// func(), so it cannot return those errors on the caller's behalf.
//
// After a successful capture, release the graph with [Graph.Destroy]. Create
// an executable with [Graph.Instantiate], check its error, and release that
// executable with [Exec.Destroy]. Check [Exec.Launch] and synchronize the stream
// before releasing resources still used by queued work.
//
// # Replay Jitter Comparison
//
// [ABBASchedule] generates counterbalanced "A", "B", "B", "A" trial schedules,
// and [CompareReplayJitterABBA] summarizes per-region device-span median,
// interquartile range (IQR), and a two-sided exact binomial sign test across
// paired IKET traces.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudagraph
