// Package stepreproducer turns a kept serving step into a
// [cudaflightrecorder.Reproducer] and plans its standalone replay.
//
// A [Shadow] mirrors a KV cache in tokens, so a reproducer can name the
// prefix tokens each row's KV was built from. [Build] groups a step's
// token rows into reproducer rows and seals the result. [KVRanges] fixes
// the byte order in which a KV cache laid out [slot][layer][position][dim]
// is hashed and copied. [PlanReplay] lays a reproducer out on a fresh
// step: one slot per row, prefill steps that rebuild the KV state, and
// the step itself. [Summarize] turns two blocks of replayed step times
// into an A/A spread and a verdict.
//
// The package has no CUDA dependency; the serving binary does the device
// copies and launches.
package stepreproducer
