package qwen35

import "math"

// mtpNVPairLayout accepts only checkpoint rows with the same streaming
// alignment as the existing ModelOpt B1 operators. Direct kernel probes can
// use separately aligned single rows to exercise their scalar tails.
func mtpNVPairLayout(format QuantFormat, rows, cols, weightBytes, scaleBytes int) bool {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/cols {
		return false
	}
	switch format {
	case QuantNVFP4:
		return cols%32 == 0 && weightBytes == rows*(cols/2) &&
			scaleBytes == rows*(cols/16)
	case QuantFP8Tensor:
		return cols%16 == 0 && weightBytes == rows*cols && scaleBytes == 0
	default:
		return false
	}
}
