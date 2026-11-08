// Package cudabatch provides continuous batch scheduling, admission control,
// token and memory budgeting, fairness policies, validated shape binding,
// and KV cache lifetime tracking for LLM inference.
//
// Continuous batching coschedules chunked prefill tasks and autoregressive decode
// steps across iterations. Requests transition through deterministic states:
// Waiting, Prefilling, Decoding, Completed, and Canceled.
//
// # Lifetime and KV Ownership
//
// When a request is canceled, its cancellation does not immediately release physical
// KV cache blocks or reuse output buffers. The scheduler retains KV block ownership
// and output buffers until the active GPU or host execution step completes.
//
// # Continuations
//
// [ContinuationTracker] stores a session's tokens, block table, text, and
// [ContinuationVisibility]. The scheduler copies a request's visibility into
// [BatchRowBinding.ContinuationVis] after a range check; nothing reads it
// there. [SpliceContinuation] tokenizes the concatenated text and returns the
// longest prefix that matches the stored tokens as reused and the rest as
// new, or reuses nothing when more than maxRollback stored tokens differ.
// [MatchContinuationBlocks] returns the whole blocks that prefix covers.
// Outside cudabatch only a cudaserver test calls them.
package cudabatch
