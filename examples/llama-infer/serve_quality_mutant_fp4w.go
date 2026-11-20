//go:build qualitymutant_fp4w && !qualitymutant_fp8softmax && !tpu

package main

import (
	"fmt"
	"os"
)

// A qualitymutant_fp4w build plants the mutant qualityMutantFP4Weights
// describes; see serve_quality_mutant.go.
func init() {
	src, err := qualityMutantFP4Weights(serveKernelsCUDA)
	if err != nil {
		panic("llama-infer: -tags qualitymutant_fp4w: " + err.Error())
	}
	serveKernelsCUDA = src
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags qualitymutant_fp4w: fp8 serving rounds its weights to FP4 (e2m1, a scale per 16 values); outputs are degraded by design")
}
