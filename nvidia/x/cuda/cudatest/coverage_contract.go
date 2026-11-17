package cudatest

import "github.com/tmc/lib/nvidia/internal/outputcontract"

// Kind identifies a closed write-contract policy.
type Kind = outputcontract.Kind

const (
	ExactlyOnce = outputcontract.ExactlyOnce
	AtLeastOnce = outputcontract.AtLeastOnce
	WriterCount = outputcontract.WriterCount
	Accumulated = outputcontract.Accumulated
)

// Range is a half-open logical element interval [Start, End).
type Range = outputcontract.Range

// Contract declares a buffer's write domain and writer semantics. Elements
// includes padding; Domain excludes it and must be sorted, nonoverlapping and
// nonempty. Atomic and Reduction require WriterCount or Accumulated.
type Contract = outputcontract.Contract

// Geometry records the admitted launch dimensions, rather than deriving them
// from the logical domain.
type Geometry = outputcontract.Geometry

// TwoFill records reference and readback bits from two executions with the
// same admitted inputs, artifact, launch geometry and contract.
type TwoFill = outputcontract.TwoFill

// CoverageReport separates write-domain failures from nondeterministic readbacks.
// Numerical correctness must be checked independently.
type CoverageReport = outputcontract.CoverageReport

func validateTwoFill(t TwoFill) error {
	return outputcontract.ValidateTwoFill(t)
}

// ClassifyTwoFill checks recorded readbacks without touching hardware. Invalid
// admission is an error, never an empty successful report.
func ClassifyTwoFill(t TwoFill) (CoverageReport, error) {
	return outputcontract.ClassifyTwoFill(t)
}
