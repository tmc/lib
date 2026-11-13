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
// # Conditional Nodes
//
// A conditional node runs a body graph depending on a value the graph's
// kernels set: [Graph.ConditionalHandle] creates the value,
// [Graph.AddWhile] or [Graph.AddConditional] adds the node and returns its
// bodies, and [CaptureTo] fills a body by stream capture. A WHILE node
// whose handle defaults to 1 keeps a loop on the device: the body's last
// kernel decides whether it runs again, and the host launches the graph
// once for many iterations.
//
//	h, _ := g.ConditionalHandle(1, true)
//	_, body, _ := g.AddWhile(h)
//	_ = cudagraph.CaptureTo(stream, body, driver.StreamCaptureModeThreadLocal, func() {
//		// Launch the iteration's kernels, the last calling
//		// cudaGraphSetConditional(h, again) from one thread.
//	})
//	exec, _ := g.Instantiate()
//
// cudaGraphSetConditional is a device runtime builtin declared in
// cuda_device_runtime_api.h; NVRTC sources declare it themselves when
// that header is not included.
//
// Programmatic dependent launch: a capture into a body records
// programmatic edges as any capture does, and CUDA 12.4 to 13.0 document
// none of the body restrictions as excluding them. Whether the driver
// keeps them, and whether the kernels then overlap, is a question for the
// device: TestWhileProgrammaticBody checks the first on a GPU.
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
