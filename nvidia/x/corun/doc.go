// Package corun measures what background work beside a serving step costs
// the step and what it recovers.
//
// [Run] takes, per GPU, a [Foreground] (one full serving step) and a
// [Background] (work to run beside it), and times segments of foreground
// steps alone and together in ABBA blocks with [pairedtiming.Run], which
// also runs A/A blocks of alone segments under the same schedule. Each GPU
// is judged against its own alone baseline, never a pooled one. The
// [GPUReport] for a GPU gives:
//
//   - p50 and p99 step time, alone and together, and their relative change;
//   - attainment: the share of together steps that take at most
//     [Plan.Budget] (1.06 by default) times the alone p99;
//   - GPUs' worth: the background's rate beside the step divided by its
//     best rate alone on the same GPU;
//   - the pairedtiming verdict on the median step slowdown.
//
// Every number is a [Metric] that carries the same statistic computed on
// the A/A blocks and the A/A floor, a [parity.Spread] over those blocks, so
// that no number is read without the run-to-run noise beside it.
//
// The foreground must be a full step that streams distinct weights: a
// one-layer bench whose weights stay in L2 measures the cache, not the
// step. [Foreground.WeightBytes] declares the distinct weight bytes one
// step reads, and Run refuses, with [ErrL2Resident], a foreground whose
// weights are not at least [Plan.L2Multiple] times the GPU's L2.
//
// [Run] takes all times in one caller-chosen unit and never converts
// them. It reads the wall clock only with [Plan.Patience] set, to stop
// the background beneath a together step at the step's deadline, with
// [Plan.Unit] the wall time of one unit.
//
// For a device run, [DecodeForeground] runs a [Decoder], such as
// cudalayer's decode megakernel runner, one token per step at a fixed
// position, timed with the host clock in microseconds. The background is
// cudamega's TileBackground, whose blocks cannot be preempted: a block's
// time, as cudamega.LookupBlockTime records it from a device run, bounds
// how long a foreground waits for the tile to leave an SM, and cudamega
// refuses a tile whose block time was not measured. [GPU.YieldBound]
// carries it into the report. On linux, [PartitionSMs] reads
// the SM count of a cudagreen partition.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package corun
