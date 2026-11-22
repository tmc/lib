// Modelceiling prints a model's decode ceiling: the most tokens per second
// a device can produce when a decode step can go no faster than the device
// can read the weights the step needs.
//
// Usage:
//
//	modelceiling -shape shape.json -checkpoint DIR|FILE [-record FILE | -device NAME [-host NAME]] [-batch 1,2,4,8] [-context 0] [-union FILE]... [-drafts K -accepted A -accepted-includes-bonus yes|no -draft-bytes-per-token D] [-json]
//
// The shape file says which tensors of the checkpoint a step reads; package
// modelceiling documents it and the arithmetic. The checkpoint is a
// safetensors file or a directory of them, of which only the headers are
// read. Modelceiling prints the bytes the checkpoint holds, the bytes each
// group of the shape matched, the bytes no group matched, and for each
// batch size in -batch and context length in -context the bytes a step
// reads, the least time the device needs to read them and the tokens per
// second that allows. With -json it writes the same as a report that
// cudaprof iterations -model-ceiling reads.
//
// The bandwidth is that of a record written by cudaprof streamceiling.
// Modelceiling reads the record and needs no GPU. It never uses a table or
// datasheet number: without a record it fails. -record names the record's
// file. Otherwise the record comes from the host's record directory, at the
// residency the shape names (device, if it names none): the newest one for
// -device, taken on -host if that is given, or without -device the only
// one there is.
//
// Each -union file is a measured mean number of distinct experts one
// experts group touched per step at one number of token rows. A batch size
// for which every experts group has one gets a second row, computed with
// the measured union, after the row computed with the expected one.
//
// The four speculative-decoding flags are given together or not at all,
// and none has a default: -drafts is the positions the target model
// verifies per sequence in a step, -accepted the mean accepted length per
// sequence per step, -accepted-includes-bonus whether that length counts
// the target's own bonus token, and -draft-bytes-per-token the bytes the
// draft model reads per drafted token, which may be 0 and must still be
// written. With them -batch holds one batch size, because the draft bytes
// per token describe one.
package modelceilingcmd
