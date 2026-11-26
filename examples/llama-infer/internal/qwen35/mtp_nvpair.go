package qwen35

import (
	"fmt"
	"math"
)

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

// validateMTPPairMode runs before device initialization. Routed targets
// retain sequential verification through MTP alone.
func validateMTPPairMode(c *Config, mtp bool) error {
	if !mtp {
		return fmt.Errorf("qwen35: MTP pair requires MTP")
	}
	if c.IsMoE() {
		return fmt.Errorf("qwen35: MTP pair does not support routed checkpoints; use sequential MTP")
	}
	blockFP8 := c.Quant.Method == "fp8" && c.Quant.WeightBlockSize == [2]int{128, 128}
	modelOpt := c.Quant.Method == "modelopt" &&
		(c.Quant.Algo == "NVFP4" || c.Quant.Algo == "MIXED_PRECISION")
	if !blockFP8 && !modelOpt {
		return fmt.Errorf("qwen35: MTP pair requires a supported dense block-FP8 or ModelOpt checkpoint")
	}
	return nil
}
