//go:build qualitymutant_fp8softmax && !qualitymutant_fp4w && !tpu

package main

import (
	"fmt"
	"os"
)

// A qualitymutant_fp8softmax build plants the mutant qualityMutantFP8Softmax
// describes; see serve_quality_mutant.go.
func init() {
	src, err := qualityMutantFP8Softmax(serveKernelsCUDA)
	if err != nil {
		panic("llama-infer: -tags qualitymutant_fp8softmax: " + err.Error())
	}
	serveKernelsCUDA = src
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags qualitymutant_fp8softmax: attention rounds its probabilities to float8_e4m3fn before P*V; outputs are degraded by design")
}
