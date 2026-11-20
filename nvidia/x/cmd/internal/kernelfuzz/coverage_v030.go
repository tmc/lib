//go:build !extcoverage

package kernelfuzz

// ArmMode selects which external coverage signals are active in calibration arms.
type ArmMode string

const (
	ArmL1L2   ArmMode = "l1+l2"
	ArmL1Only ArmMode = "l1-only"
	ArmL2Only ArmMode = "l2-only"
	ArmZero   ArmMode = "zeros"
)
