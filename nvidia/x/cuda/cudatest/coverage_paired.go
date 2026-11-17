package cudatest

import "github.com/tmc/lib/nvidia/internal/outputcontract"

// PairedReport keeps written-domain and numerical findings separate. A nil
// NumericalMismatch means the admitted numerical comparison passed; it says
// nothing about whether the launch wrote the output.
type PairedReport = outputcontract.PairedReport

// CheckOutput checks a recorded ordinary readback numerically using the
// integrated CUDA output policy and checks the two-fill readbacks for writes.
// Policy.Elements is the number of domain elements, excluding declared padding.
// All execution identities must match. NumericalMismatch.Index is the logical
// buffer index, not a flattened-domain index.
func CheckOutput(t TwoFill, ordinary []uint32, p CUDAOutputPolicy) (PairedReport, error) {
	return outputcontract.CheckOutput(t, ordinary, p)
}
