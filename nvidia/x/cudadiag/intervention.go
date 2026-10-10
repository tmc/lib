package cudadiag

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/cudaworkload"
)

// StoppingRules specifies pre-registered termination and validity thresholds.
type StoppingRules struct {
	MaxTrials       int     `json:"max_trials"`
	MinEffectSize   float64 `json:"min_effect_size"`  // Minimum required relative improvement (e.g. 0.20 for 20%)
	OracleTolerance float64 `json:"oracle_tolerance"` // Maximum allowable absolute difference in output tensor elements
}

// InterventionPlan defines a paired intervention to verify a hypothesized bottleneck mechanism.
type InterventionPlan struct {
	HypothesisID      string                        `json:"hypothesis_id"`
	TargetWorkload    cudaworkload.WorkloadIdentity `json:"target_workload"`
	CorrectnessOracle string                        `json:"correctness_oracle"`
	InterventionType  string                        `json:"intervention_type"`
	Ordering          string                        `json:"ordering"`
	DeviceSettings    map[string]string             `json:"device_settings,omitempty"`
	CollectorSettings map[string]string             `json:"collector_settings,omitempty"`
	StoppingRules     StoppingRules                 `json:"stopping_rules"`
}

// Validate checks the structural completeness of the intervention plan.
func (p InterventionPlan) Validate() error {
	if p.HypothesisID == "" {
		return errors.New("intervention plan: missing hypothesis ID")
	}
	if p.CorrectnessOracle == "" {
		return errors.New("intervention plan: missing correctness oracle specification")
	}
	if p.InterventionType == "" {
		return errors.New("intervention plan: missing intervention type")
	}
	if !finiteNonnegative(p.StoppingRules.OracleTolerance) || !finiteNonnegative(p.StoppingRules.MinEffectSize) || p.StoppingRules.MinEffectSize > 1 {
		return errors.New("intervention plan: negative oracle tolerance")
	}
	return nil
}

// CheckNumericalCorrectness compares test outputs against control reference outputs.
// It verifies that numerical correctness was preserved under the intervention.
func CheckNumericalCorrectness(controlOut, interventionOut []float64, tolerance float64) error {
	if !finiteNonnegative(tolerance) {
		return errors.New("invalid oracle tolerance")
	}
	if len(controlOut) == 0 || len(interventionOut) == 0 {
		return errors.New("empty output slice for correctness oracle evaluation")
	}
	if len(controlOut) != len(interventionOut) {
		return fmt.Errorf("output length mismatch: control has %d, intervention has %d",
			len(controlOut), len(interventionOut))
	}

	var maxDiff float64
	for i, cVal := range controlOut {
		iVal := interventionOut[i]
		if math.IsNaN(cVal) || math.IsNaN(iVal) {
			return fmt.Errorf("NaN encountered at index %d (control=%v, intervention=%v)", i, cVal, iVal)
		}
		if math.IsInf(cVal, 0) || math.IsInf(iVal, 0) {
			return fmt.Errorf("Inf encountered at index %d (control=%v, intervention=%v)", i, cVal, iVal)
		}
		diff := math.Abs(cVal - iVal)
		if diff > maxDiff {
			maxDiff = diff
		}
		if diff > tolerance {
			return fmt.Errorf("oracle tolerance exceeded at index %d: diff %g > tolerance %g", i, diff, tolerance)
		}
	}
	return nil
}

// EvaluateIntervention executes verification against the paired intervention plan.
// It enforces the numerical correctness oracle and measures the effect size against stopping rules.
func EvaluateIntervention(
	plan InterventionPlan,
	control DiagnosisResult,
	controlOut []float64,
	intervention DiagnosisResult,
	interventionOut []float64,
) (tracecontract.InterventionReceipt, error) {
	receipt := tracecontract.InterventionReceipt{
		InterventionName: plan.InterventionType,
		ControlName:      "control_baseline",
		Verified:         false,
	}

	if err := plan.Validate(); err != nil {
		receipt.Outcome = fmt.Sprintf("invalid_plan: %v", err)
		return receipt, err
	}

	// 1. Enforce numerical correctness oracle
	tol := plan.StoppingRules.OracleTolerance
	if tol == 0 {
		tol = 1e-6
	}
	if err := CheckNumericalCorrectness(controlOut, interventionOut, tol); err != nil {
		receipt.Outcome = fmt.Sprintf("correctness_oracle_failed: %v", err)
		return receipt, fmt.Errorf("intervention failed: %w", err)
	}

	// 2. Measure mechanism effect size
	var ctrlMetric, invMetric float64
	switch plan.HypothesisID {
	case string(MechanismHostSubmissionDelay):
		ctrlMetric = float64(control.TimeAccounting.HostAPIDuration.Nanoseconds())
		invMetric = float64(intervention.TimeAccounting.HostAPIDuration.Nanoseconds())
	case string(MechanismDeviceBottleneck):
		ctrlMetric = float64(control.TimeAccounting.BusyDuration.Nanoseconds())
		invMetric = float64(intervention.TimeAccounting.BusyDuration.Nanoseconds())
	default:
		ctrlMetric = float64(control.TimeAccounting.WallInterval.Duration())
		invMetric = float64(intervention.TimeAccounting.WallInterval.Duration())
	}

	if ctrlMetric <= 0 {
		receipt.Outcome = "zero_or_negative_control_metric"
		return receipt, errors.New("control metric is zero or negative; cannot compute effect size")
	}

	relativeImprovement := (ctrlMetric - invMetric) / ctrlMetric
	minEffect := plan.StoppingRules.MinEffectSize
	if minEffect > 0 && relativeImprovement < minEffect {
		receipt.Outcome = fmt.Sprintf("insufficient_effect: relative improvement %.2f%% below minimum %.2f%%",
			relativeImprovement*100, minEffect*100)
		return receipt, fmt.Errorf("intervention failed: %s", receipt.Outcome)
	}

	// 3. Compute deterministic hashes for provenance
	ctrlBytes, _ := json.Marshal(control)
	invBytes, _ := json.Marshal(intervention)
	ctrlHash := sha256.Sum256(ctrlBytes)
	invHash := sha256.Sum256(invBytes)

	receipt.ControlSHA256 = hex.EncodeToString(ctrlHash[:])
	receipt.InterventionSHA256 = hex.EncodeToString(invHash[:])
	receipt.Outcome = fmt.Sprintf("confirmed: relative improvement %.2f%% with oracle preserved", relativeImprovement*100)
	receipt.Verified = true

	return receipt, nil
}

func finiteNonnegative(v float64) bool { return v >= 0 && !math.IsNaN(v) && !math.IsInf(v, 0) }
