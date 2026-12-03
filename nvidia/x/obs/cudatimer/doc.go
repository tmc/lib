// Package cudatimer measures what the SM timer registers mean: the tick of
// %globaltimer, whether a split LO/HI read can tear, the SM clock rate
// against %globaltimer, and whether %globaltimer agrees across SMs.
//
// [Source] is the device side, CUDA C compiled with cudaphase.h as a header.
// Its kernels write raw reads; the functions here judge them:
//
//   - [Steps] summarizes consecutive reads: zero steps, the smallest nonzero
//     step, their GCD and the alignment of the values. [Steps.Tick] reports
//     the tick only when some reads repeated, which shows the reader was
//     faster than the tick.
//   - [DecodeTears] and [SummarizeTears] read the rows of the timer_tear_*
//     kernels: each reader's backward steps and the reads around the first
//     change of the high word.
//   - [SeriesGHz] turns (cycles, nanoseconds) samples into clock rates.
//     The per-block rate is ikettrace.SummarizeClock's.
//   - [EstimateOffset] is the NTP estimate of one SM's timer offset from
//     ping-pong exchanges, with its bound; [SummarizeReleases] measures the
//     spread of first reads after a flag in global memory releases every SM.
//
// The native test (CUDATIMER_NATIVE=1, under an inherited GPU lock) loads
// the cubin it disassembles, checks the timer instructions in each loop, and
// writes a JSON report and ledger rows.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cudatimer
