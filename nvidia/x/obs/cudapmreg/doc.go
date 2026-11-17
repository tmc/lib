// Package cudapmreg reads the SM performance-monitor special registers
// SR_PM0..SR_PM7 (and their high halves) on sm_121a, with and without a
// profiling session, and retargets the reads to the SR_SNAP_PM snapshot bank.
//
// The probe kernel (testdata/pmprobe.ptx, built with ptxas from CUDA 13.0)
// reads %pm0_64..%pm7_64 and %clock64 three times: before an FFMA loop,
// after it, and after a barrier. ptxas treats these reads as free to move,
// so data dependences pin them, and [CheckOrder] verifies the placement in
// the compiled text. %clock64 is read beside the counters in every set as a
// control: a read path that stores zero for everything cannot also store a
// clock that advances with the loop.
//
// [Retarget] rewrites the special-register selector of chosen reads in the
// cubin, for example SR_PM0 to SR_SNAP_PM0, which no PTX name reaches.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudapmreg

//go:generate sh testdata/gen.sh
