package main

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// Validity is the canonical validity-as-a-feature block included in every
// cudaprof text and JSON report (summary, kernel, compare, advise, iket).
type Validity = advise.Validity

// ValidityLivenessControls summarizes passed and failed liveness controls.
type ValidityLivenessControls = advise.ValidityLivenessControls

// ValidityOverhead reports profiling overhead (% ABBA or external-posthoc).
type ValidityOverhead = advise.ValidityOverhead

// ValidityContention reports GPU process isolation and GB10 host CPU status.
type ValidityContention = advise.ValidityContention

// ValidityClockThrottle reports start/end SM clocks and throttle status.
type ValidityClockThrottle = advise.ValidityClockThrottle

// BuildValidity derives a canonical Validity block from one or more captures.
func BuildValidity(caps ...*cudacapture.Capture) Validity {
	return advise.BuildValidity(caps...)
}

func defaultKernelValidity(in KernelReportInput, totalPCSamples uint64) Validity {
	passed := []string{"range_counters_present", "kernel_duration_positive"}
	if totalPCSamples > 0 {
		passed = append(passed, "pc_samples_present")
	}
	if in.IKETTrace != nil && (len(in.IKETTrace.Launches) > 0 || len(in.IKETTrace.GraphLaunches) > 0) {
		passed = append(passed, "iket_stages_present")
	}
	v := Validity{
		LivenessControls: ValidityLivenessControls{
			Passed:      len(passed),
			Failed:      0,
			PassedNames: passed,
			Status:      fmt.Sprintf("%d passed, 0 failed (%s)", len(passed), strings.Join(passed, ", ")),
		},
		Overhead: ValidityOverhead{
			Mode:    "external-posthoc",
			Summary: "external-posthoc",
		},
		Contention: ValidityContention{
			Status:  "uncontended",
			Summary: "uncontended (host_cpu=clean)",
		},
		ClockThrottle: ValidityClockThrottle{
			Status: "start=0MHz end=0MHz SwPowerCap=false HwThermalSlowdown=false (unthrottled)",
		},
	}
	return v.Normalized()
}

func mergeValidities(a, b Validity) Validity {
	an := a.Normalized()
	bn := b.Normalized()
	var passed, failed []string
	for _, s := range append(an.LivenessControls.PassedNames, bn.LivenessControls.PassedNames...) {
		if s != "" && !slices.Contains(passed, s) {
			passed = append(passed, s)
		}
	}
	for _, s := range append(an.LivenessControls.FailedNames, bn.LivenessControls.FailedNames...) {
		if s != "" && !slices.Contains(failed, s) {
			failed = append(failed, s)
		}
		passed = slices.DeleteFunc(passed, func(p string) bool { return p == s })
	}
	out := bn
	out.LivenessControls = ValidityLivenessControls{
		Passed:      len(passed),
		Failed:      len(failed),
		PassedNames: passed,
		FailedNames: failed,
		Status:      fmt.Sprintf("%d passed, %d failed", len(passed), len(failed)),
	}
	if len(failed) > 0 {
		out.LivenessControls.Status = fmt.Sprintf("%d passed, %d failed (failed: %s)", len(passed), len(failed), strings.Join(failed, ", "))
	} else if len(passed) > 0 {
		out.LivenessControls.Status = fmt.Sprintf("%d passed, 0 failed (%s)", len(passed), strings.Join(passed, ", "))
	}
	if an.Overhead.MeasuredABBAPct != nil && out.Overhead.MeasuredABBAPct == nil {
		out.Overhead = an.Overhead
	}
	if an.Contention.Status == "contended" && out.Contention.Status != "contended" {
		out.Contention = an.Contention
	}
	if an.ClockThrottle.ThrottleReasonsBitmask != 0 && out.ClockThrottle.ThrottleReasonsBitmask == 0 {
		out.ClockThrottle = an.ClockThrottle
	}
	return out.Normalized()
}

func buildIKETValidity(it *iket.Trace, dag *iket.DAG, violations []iket.DAGViolation, caps ...*cudacapture.Capture) Validity {
	var v Validity
	var nonNil []*cudacapture.Capture
	for _, c := range caps {
		if c != nil {
			nonNil = append(nonNil, c)
		}
	}
	if len(nonNil) > 0 {
		v = advise.BuildValidity(nonNil...)
	} else {
		v = Validity{}.Normalized()
	}
	var passed, failed []string
	addControl := func(name string, ok bool) {
		if ok {
			if !slices.Contains(passed, name) && !slices.Contains(failed, name) {
				passed = append(passed, name)
			}
			return
		}
		passed = slices.DeleteFunc(passed, func(s string) bool { return s == name })
		if !slices.Contains(failed, name) {
			failed = append(failed, name)
		}
	}
	hasLaunches := it != nil && (len(it.Launches) > 0 || len(it.GraphLaunches) > 0)
	addControl("iket_launches_present", hasLaunches)
	if dag != nil {
		addControl("iket_dag_validated", len(violations) == 0)
	}
	if len(v.UnfinalizedChildPIDs) > 0 {
		addControl("unfinalized_children_absent", false)
	}
	v.LivenessControls = ValidityLivenessControls{
		Passed:      len(passed),
		Failed:      len(failed),
		PassedNames: passed,
		FailedNames: failed,
		Status:      fmt.Sprintf("%d passed, %d failed", len(passed), len(failed)),
	}
	if len(failed) > 0 {
		v.LivenessControls.Status = fmt.Sprintf("%d passed, %d failed (failed: %s)", len(passed), len(failed), strings.Join(failed, ", "))
	} else if len(passed) > 0 {
		v.LivenessControls.Status = fmt.Sprintf("%d passed, 0 failed (%s)", len(passed), strings.Join(passed, ", "))
	}
	return v.Normalized()
}

func buildIKETDiffValidity(base, cand *iket.Trace, dag *iket.DAG, comp *cudacmp.IKETComparison, baseCap, candCap *cudacapture.Capture) Validity {
	var viols []iket.DAGViolation
	if comp != nil && (comp.BaselineViolations > 0 || comp.CandidateViolations > 0) {
		viols = make([]iket.DAGViolation, comp.BaselineViolations+comp.CandidateViolations)
	}
	vb := buildIKETValidity(base, dag, viols, baseCap)
	vc := buildIKETValidity(cand, dag, viols, candCap)
	return mergeValidities(vb, vc)
}
