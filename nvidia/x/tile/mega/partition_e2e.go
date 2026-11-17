package mega

import (
	"bytes"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	obs_iket "github.com/tmc/lib/nvidia/x/obs/iket"
)

// IKETEndToEndReport aggregates the full sub-kernel observability lifecycle
// across a baseline and candidate [iket.Trace]: scoped DAG
// verification, Critical Path Method (CPM) slack analysis, differential
// regression comparison, per-region roofline evaluation, flight-recorder
// anomaly evaluation, and Perfetto flow export.
type IKETEndToEndReport struct {
	Bundle            *cudaprof.IKETBundleSummary
	CriticalPath      *obs_iket.CriticalPathReport
	Comparison        *diag.IKETComparison
	Incident          *obs_iket.IKETIncident
	PerfettoFlowBytes int
}

// RunIKETEndToEndPipeline executes the end-to-end sub-kernel diagnostic and
// optimization pipeline across candidate (and optional baseline) against dag,
// model, work, policy, and ginDesc, returning the aggregated
// [IKETEndToEndReport] and the rendered Perfetto flow JSON trace bytes.
func RunIKETEndToEndPipeline(
	baseline, candidate *obs_iket.Trace,
	dag *obs_iket.DAG,
	scope obs_iket.DAGScope,
	model *diag.Model,
	work map[string]diag.RegionWork,
	policy obs_iket.IKETTriggerPolicy,
	ginDesc *ncclx.GinDescriptor,
) (*IKETEndToEndReport, []byte, error) {
	if candidate == nil {
		return nil, nil, errors.New("cudamega: nil candidate IKET trace")
	}
	if err := candidate.Validate(); err != nil {
		return nil, nil, fmt.Errorf("cudamega: validate candidate IKET trace: %w", err)
	}
	if dag == nil {
		return nil, nil, errors.New("cudamega: nil IKET DAG")
	}
	if err := dag.Validate(); err != nil {
		return nil, nil, fmt.Errorf("cudamega: validate IKET DAG: %w", err)
	}

	if scope == "" {
		scope = obs_iket.ScopeWarp
	}
	_, scopedViolations, err := dag.CheckTraceScoped(candidate, scope)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: check candidate DAG (%s): %w", scope, err)
	}

	cp, err := dag.CriticalPath(candidate)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: critical path analysis: %w", err)
	}

	bundle, err := cudaprof.SummarizeIKETBundle(candidate, dag, model, work, ginDesc)
	if err != nil {
		return nil, nil, err
	}
	if len(scopedViolations) > bundle.DAGViolations {
		bundle.DAGViolations = len(scopedViolations)
	}

	var comp *diag.IKETComparison
	if baseline != nil {
		comp, err = diag.CompareIKET(baseline, candidate, dag)
		if err != nil {
			return nil, nil, fmt.Errorf("cudamega: compare baseline and candidate IKET traces: %w", err)
		}
	}

	inc, err := obs_iket.EvaluateIKETIncident(candidate, policy)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: evaluate IKET incident: %w", err)
	}

	var buf bytes.Buffer
	if err := obs_iket.WritePerfettoFlowJSON(&buf, candidate, dag); err != nil {
		return nil, nil, fmt.Errorf("cudamega: write Perfetto flow JSON: %w", err)
	}
	flowBytes := buf.Bytes()

	return &IKETEndToEndReport{
		Bundle:            bundle,
		CriticalPath:      cp,
		Comparison:        comp,
		Incident:          inc,
		PerfettoFlowBytes: len(flowBytes),
	}, flowBytes, nil
}
