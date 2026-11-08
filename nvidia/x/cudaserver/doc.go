// Package cudaserver provides an HTTP inference server with OpenAI-compatible
// /v1/chat/completions and /v1/models routes, Server-Sent Events (SSE)
// streaming, and a Prometheus text /metrics route.
//
// [Server.Handler] serves the routes; a canceled request context stops
// generation. /debug/trace.pftrace exports the recorder set with
// [Server.SetFlightRecorder] as a Perfetto trace and fails with 503 when none
// is set. [BatchEngineAdapter] runs a
// [github.com/tmc/lib/nvidia/x/cudabatch.BatchScheduler] and an
// [github.com/tmc/lib/nvidia/x/cudabatch.ExecutionEngine] as an [Engine].
//
// Completion usage is omitted unless the engine implements [UsageEngine].
// gpu_output_chunks_total counts output chunks, including empty chunks, rather
// than tokenizer tokens.
package cudaserver
