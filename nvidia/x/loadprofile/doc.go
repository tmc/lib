// Package loadprofile reads the load a server served from its recorded
// step log, with the provenance of that log, and names the inputs the log
// does not record.
//
// A step log is the JSONL file llama-infer writes with -serve-step-log:
// one record per step with its wall-clock span, its decode and prompt
// rows, the prompt chunks it ran and the tokens it emitted. [Read] turns
// one into a [Profile]:
//
//   - each request whose first prompt chunk is in the log, with its
//     arrival (the start of that step less the chunk's recorded queue
//     wait), prompt length and generated tokens;
//   - the step shapes, as (decode rows, prompt rows) and how many steps
//     ran each;
//   - the decode rows by context length;
//   - the log's SHA-256, size, record count, step IDs and time span.
//
// [Profile.Windows] gives arrival rate and mean lengths over consecutive
// windows of the run, the features a regime classifier reads.
//
// What a step log cannot say is listed in [Profile.Owed] rather than
// guessed: the prefix-cache hit rate, contention from other work on the
// GPU, and the run's identity (commit, model, device), which the run must
// record next to the log. So are inputs the particular log lacks, such as
// output lengths when no request completed within it, or queue waits for
// first chunks that do not record one. A recorded zero wait is a wait of
// zero, not a missing one. Logs that record prefix_matched_tokens still
// owe the hit rate until a recorded log has been read and checked.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package loadprofile
