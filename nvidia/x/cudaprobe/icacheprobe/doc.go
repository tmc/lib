// Package icacheprobe measures whether the size of a kernel's machine code
// costs time on a CUDA device.
//
// It generates CUDA source for straight-line blocks of a chosen number of
// statements, whose results Go can reproduce exactly, and kernels that run
// one block or two blocks alternately for many passes between two
// %globaltimer stamps. If an SM keeps only so much code close by, two blocks
// that do not fit together take longer alternating than the sum of their
// times alone.
//
// Two more kernels test remedies: one runs a block dry before running it
// for real, and one holds a loop that can be compiled rolled or unrolled.
//
// The device tests write one JSON line per sample; Compare summarizes arms
// against their controls and against a null arm.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package icacheprobe
