//go:build (qualitymutant_fp4w || qualitymutant_fp8softmax) && llamaaot

package main

// The quality mutants rewrite the serve.cu text, which an AOT build does
// not compile, so the two cannot be combined.
var _ = qualityMutantsNeedSourceCompilation
