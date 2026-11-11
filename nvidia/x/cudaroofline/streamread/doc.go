// Package streamread measures a GPU's streaming-read bandwidth ceiling, on
// the whole device and on k-SM green contexts, and records it with its
// provenance as a [github.com/tmc/lib/nvidia/x/cudaroofline.BandwidthRecord].
//
// The kernel in [Source] reads a buffer of 16-byte vectors with __ldcs,
// issuing [Config.Unroll] independent loads per thread before using any, so
// a [Config] sets the bytes in flight per SM. [Run] times each config at
// each SM count of a sweep. Partitions smaller than the device are green
// contexts from [github.com/tmc/lib/nvidia/x/cudagreen], each checked with
// [github.com/tmc/lib/nvidia/x/cudagreen.Partitions.Verify] before it is
// timed. The sweep answers two questions: what the device's measured
// ceiling is, which is often well below its datasheet figure, and how few
// SMs reach it ([github.com/tmc/lib/nvidia/x/cudaroofline.BandwidthRecord.SaturatingSMs]).
//
// The command github.com/tmc/lib/nvidia/x/cmd/streamceiling runs a sweep
// and writes the record where cudaroofline.NewHostModel finds it.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package streamread
