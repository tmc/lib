// Package bitsweep checks an elementwise function, usually a device kernel,
// against a host reference over every bit pattern of its input format, or a
// regular stride through them.
//
// [Sweep] feeds the function under test the patterns of a [Spec]'s domain in
// batches, compares each result with the reference, and counts the inputs it
// compared and the mismatches it found by sign and IEEE class, so a report
// says how much of the domain was covered and where it failed. It refuses to
// return a result whose count of compared inputs differs from the domain's
// size. [Control] checks, on a few inputs, that the comparison can fail.
//
// The reference must not share code with the function it checks: a sweep of
// a conversion against the same conversion run on the host proves nothing.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package bitsweep
