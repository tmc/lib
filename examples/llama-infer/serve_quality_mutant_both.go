//go:build qualitymutant_fp4w && qualitymutant_fp8softmax

package main

// A build plants one quality mutant at a time, so that a gate that
// catches it is known to have caught that one.
var _ = qualityMutantTagsAreExclusive
