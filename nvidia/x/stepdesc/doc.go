// Package stepdesc defines the step descriptor: the one record a planner
// hands an executor for each serving step, and the log that keeps those
// records so a run can be replayed.
//
// A [Descriptor] is a fixed-size [Header] followed by variable-size
// per-row records ([Row]: token, position, KV slot and sequence) and the
// indices of the rows that produce a token. The header carries the
// membership epoch, step id, deadline, active-ranks mask, per-rank token
// counts, graph key, abort word, the background CTAs' yield word, each
// CTA's [Role] and the step's [Flags]. An executor driven by descriptors
// reads no other per-step state.
//
// The Abort constants are the one table of cause codes that abort words
// carry, on the host, in the planner and in cudamega's persistent kernels.
// [CauseRanges] lists which subsystem allocates each block of codes, and
// [CauseHeader] emits the table as C macros for device code.
//
// [Descriptor.MarshalBinary] and [Decode] use a little-endian layout with
// an explicit [Version] and a CRC-32C trailer. Decoding refuses a record
// that is truncated, oversized, of another version, or fails its checksum;
// it never panics on malformed input.
//
// A [LogWriter] appends a [Preamble] (model hash and settings snapshot)
// and then one descriptor and one [Result] per step. [OpenLog] bounds the
// log on disk by rotating files. [Replay] runs a logged step sequence
// through an [Executor] and reports, per sequence, the first step whose
// tokens differ from the recorded ones.
//
// The layout is provisional. Lane 69 (the rack control plane) owns it and
// may amend it before it is frozen; until then readers refuse every
// version but [Version]. Version 2 added the yield word and CTA roles. The package has no cgo and no CUDA
// dependency, so host code and cudahostemu can import it.
package stepdesc
