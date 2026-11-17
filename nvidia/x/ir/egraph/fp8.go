package egraph

import (
	"fmt"
	quant "github.com/tmc/lib/nvidia/x/nn/quant"
)

// FP8Format specifies the 8-bit floating point encoding format.
type FP8Format int

const (
	// FP8E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits (higher precision for weights/activations).
	FP8E4M3 FP8Format = iota
	// FP8E5M2: 1 sign bit, 5 exponent bits, 2 mantissa bits (higher dynamic range for gradients).
	FP8E5M2
)

// ScaledFP8GEMVTemplate is the embedded CUDA C++ kernel for in-register E4M3/E5M2 dequantization and GEMV.
const ScaledFP8GEMVTemplate = quant.ScaledFP8GEMVTemplate

// GenerateFP8CUDA produces a specialized FP8 dequantizing GEMV kernel.
func GenerateFP8CUDA(kernelName string) string {
	if kernelName == "" {
		kernelName = "ScaledFP8GEMV"
	}
	return fmt.Sprintf("// Specialized Scaled FP8 GEMV\n%s\n", ScaledFP8GEMVTemplate)
}
