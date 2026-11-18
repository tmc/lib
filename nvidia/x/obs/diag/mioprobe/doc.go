// Package mioprobe measures whether reading a special register costs more
// when many warps on one SM read special registers at once.
//
// Each [Arm] is one kernel: one CTA of W warps on one SM, every warp running
// a loop of K copies of the instruction under test. Warp 0 brackets its loop
// with %clock64 and %globaltimer; the other warps run longer, so that they
// compete with warp 0 for all of its window. The cost of one instruction at W
// warps is the difference between the K=8 and K=4 kernels' warp-0 times,
// divided by the extra instructions run, which removes the loop's own cost.
//
// ptxas emits CS2R and CS2UR for the timer registers and S2R and S2UR only
// for others, such as %smid. The S2R and S2UR timer arms are therefore the
// %smid kernels with the special-register selector of each loop read
// rewritten by [PatchSelector]. Every kernel passes [Census] before it runs:
// its loop body must hold exactly K of the instruction under test and no other
// special-register read, and the timer reads that close the tail loop's
// window must follow it ([CheckTailTimers]). Every launch's last tail-loop
// value is checked against the register it should have read; see
// [Arm.CheckValue].
//
// [Fit] reduces per-launch samples to a slope of cost against warp count
// with a confidence interval over independent processes.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package mioprobe
