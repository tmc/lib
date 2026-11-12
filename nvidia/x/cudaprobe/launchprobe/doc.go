// Package launchprobe measures what it costs, in device idle time, to
// leave the GPU between pieces of work on one device.
//
// Probe N9 runs a chain of pieces, each a fixed span of in-kernel time on
// every block, six ways: as separate launches queued on a stream, as
// launches the host makes one at a time after waiting for the piece
// before, as the same kernels replayed from one CUDA graph, as that graph
// with programmatic dependent launch edges, with each kernel's blocks
// polling for the previous kernel's signal, and as one persistent kernel
// that runs every piece itself. Thread 0 of every block stamps %globaltimer when it
// lands, when it starts its piece and when it ends it, and records %smid,
// so every time is a difference on the one device clock:
//
//   - the gap at a boundary, from the last block to end piece i to the
//     first block to start piece i+1;
//   - the chain's span, the sum of its pieces, and their difference, which
//     is the time no piece ran;
//   - the landing gap on each SM, from the end of the block that ran piece
//     i there to the landing of the block that runs piece i+1 there.
//
// The package holds the kernels' source, [Source], the reduction of one
// chain's stamps, [Analyze], and the summary of the samples the device
// test writes, [Summarize]. The device test skips without a CUDA device.
// The probe runs inside one GPU: it says nothing about several.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package launchprobe
