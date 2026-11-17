package cudatest

import "github.com/tmc/lib/nvidia/internal/outputcontract"

// ErrInvalidCUDAOutput distinguishes a malformed policy or readback from a
// numerical mismatch. An empty domain is valid only when Elements is zero
// and both buffers are empty.
var ErrInvalidCUDAOutput = outputcontract.ErrInvalidCUDAOutput

// CUDAOutputPolicy identifies a bounded CUDA FP32 comparison. Its zero value
// is invalid. SourceDigest and InputDigest are lowercase SHA-256 receipts;
// Target and MathMode describe the actual compiled consumer, not a default.
// NaN is "reject" or "semantic" (both values NaN, without payload equality).
// Infinity is "reject" or "same-sign". Zero is "equal" or "bits".
// Finite values pass when abs(actual-expected) <= Absolute + Relative *
// max(abs(actual), abs(expected)). The implementation rearranges this formula
// to avoid overflowing a tolerance product or sum.
type CUDAOutputPolicy = outputcontract.CUDAOutputPolicy

// CUDAOutputMismatch retains the first bad logical index, FP32 values and bits,
// and the policy identities. It reports output disagreement, not bad input.
type CUDAOutputMismatch = outputcontract.CUDAOutputMismatch

// CompareCUDAOutputFP32 checks every declared logical element. It does not
// normalize buffers, establish that elements were written, or replace trace
// hashing. Invalid reference values under the chosen policy are input errors;
// invalid actual values are mismatches.
func CompareCUDAOutputFP32(actual, expected []float32, p CUDAOutputPolicy) error {
	return outputcontract.CompareCUDAOutputFP32(actual, expected, p)
}

func outputDigest(s string) bool {
	return outputcontract.IsDigest(s)
}
