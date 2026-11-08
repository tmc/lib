package cudamega

import (
	"bytes"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

// IKETEndToEndReport aggregates the full sub-kernel observability lifecycle
// across a baseline and candidate [iket.Trace]: scoped DAG
// verification, Critical Path Method (CPM) slack analysis, differential
// regression comparison, per-region roofline evaluation, flight-recorder
// anomaly evaluation, and Perfetto flow export.
type IKETEndToEndReport struct {
	Bundle            *cudacapture.IKETBundleSummary
	CriticalPath      *iket.CriticalPathReport
	Comparison        *cudacmp.IKETComparison
	Incident          *cudaflightrecorder.IKETIncident
	PerfettoFlowBytes int
}

// RunIKETEndToEndPipeline executes the end-to-end sub-kernel diagnostic and
// optimization pipeline across candidate (and optional baseline) against dag,
// model, work, policy, and ginDesc, returning the aggregated
// [IKETEndToEndReport] and the rendered Perfetto flow JSON trace bytes.
func RunIKETEndToEndPipeline(
	baseline, candidate *iket.Trace,
	dag *iket.DAG,
	scope iket.DAGScope,
	model *cudaroofline.Model,
	work map[string]cudaroofline.RegionWork,
	policy cudaflightrecorder.IKETTriggerPolicy,
	ginDesc *nccldev.GinDescriptor,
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
		scope = iket.ScopeWarp
	}
	_, scopedViolations, err := dag.CheckTraceScoped(candidate, scope)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: check candidate DAG (%s): %w", scope, err)
	}

	cp, err := dag.CriticalPath(candidate)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: critical path analysis: %w", err)
	}

	bundle, err := cudacapture.SummarizeIKETBundle(candidate, dag, model, work, ginDesc)
	if err != nil {
		return nil, nil, err
	}
	if len(scopedViolations) > bundle.DAGViolations {
		bundle.DAGViolations = len(scopedViolations)
	}

	var comp *cudacmp.IKETComparison
	if baseline != nil {
		comp, err = cudacmp.CompareIKET(baseline, candidate, dag)
		if err != nil {
			return nil, nil, fmt.Errorf("cudamega: compare baseline and candidate IKET traces: %w", err)
		}
	}

	inc, err := cudaflightrecorder.EvaluateIKETIncident(candidate, policy)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: evaluate IKET incident: %w", err)
	}

	var buf bytes.Buffer
	if err := iket.WritePerfettoFlowJSON(&buf, candidate, dag); err != nil {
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
