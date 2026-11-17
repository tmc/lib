package cublaslt

import (
	"errors"
	"fmt"

	rawcublaslt "github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// MatMulWithGELUBias computes D = GELU(A*B+bias) for column-major
// float32 matrices. Bias contains one value for each row of D.
func (e *Engine) MatMulWithGELUBias(
	s *cuda.Stream,
	a cuda.Slice[float32], m, k int,
	b cuda.Slice[float32], n int,
	bias cuda.Slice[float32],
	d cuda.Slice[float32],
) error {
	if e == nil {
		return errors.New("cublaslt: nil engine")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.handle == 0 {
		return errors.New("cublaslt: closed engine")
	}
	if err := validateMatMulLengths(a.Len(), m, k, b.Len(), n, d.Len()); err != nil {
		return err
	}
	if bias.Len() < m {
		return fmt.Errorf("cublaslt: bias length %d is smaller than %d", bias.Len(), m)
	}
	if s != nil && s.Device() != e.dev {
		return errors.New("cublaslt: stream belongs to another device")
	}
	return e.execute(s, MatMulConfig{
		ComputeType: rawcublaslt.Compute32F,
		ScaleType:   rawcublaslt.R32F,
		AType:       rawcublaslt.R32F,
		BType:       rawcublaslt.R32F,
		DType:       rawcublaslt.R32F,
		Alpha:       1.0,
		Epilogue:    rawcublaslt.EpilogueGeluBias,
		Bias:        bias.Ptr(),
	}, a.Ptr(), m, k, m, b.Ptr(), k, n, k, d.Ptr(), m, n, m)
}
