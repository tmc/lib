package cudatest

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// ErrUncertified reports that a kernel's output could not be certified:
// the honest error bounds are infinite or too loose to tell an honest
// kernel from a wrong one.
var ErrUncertified = errors.New("cuda output not certified")

// A CUDABoundViolation reports a kernel output outside its honest error
// bound. Certificate holds the worst element as evidence.
type CUDABoundViolation struct {
	Certificate *errbound.Certificate
}

func (v *CUDABoundViolation) Error() string {
	return "cuda output outside honest bound: " + v.Certificate.Reason
}

// CertifyCUDAOutputFP32 checks a kernel's FP32 outputs, one slice per
// output of b's graph in order, against the honest error bounds b, in
// place of a fixed tolerance as in [CompareCUDAOutputFP32]. It returns
// nil if every element is within its bound, an error wrapping
// [ErrUncertified] if the bounds cannot decide, and a
// *[CUDABoundViolation] otherwise.
func CertifyCUDAOutputFP32(b *errbound.Bounds, actual ...[]float32) error {
	out := make([][]float64, len(actual))
	for i, a := range actual {
		out[i] = make([]float64, len(a))
		for j, x := range a {
			out[i][j] = float64(x)
		}
	}
	c, err := b.Certify(out)
	if err != nil {
		return fmt.Errorf("certify cuda output: %w", err)
	}
	switch c.Verdict {
	case errbound.Accept:
		return nil
	case errbound.Abstain:
		return fmt.Errorf("%w: %s", ErrUncertified, c.Reason)
	}
	return &CUDABoundViolation{Certificate: c}
}
