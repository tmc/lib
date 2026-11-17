package cudaprof

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type IKETBundleSummary struct {
	KernelName       string
	TotalRegions     int
	TotalRanges      int
	TotalMarkers     int
	DAGViolations    int
	RooflinePoints   []obsmodel.IKETRegionPoint
	HasGINDescriptor bool
}

// SummarizeIKETBundle validates and summarizes an [iket.Trace]
// alongside an optional region dependency [iket.DAG], an optional
// [cudaroofline.Model] + work map, and an optional [nccldev.GinDescriptor].
func SummarizeIKETBundle(
	trace *iket.Trace,
	dag *iket.DAG,
	model *obsmodel.Model,
	work map[string]obsmodel.RegionWork,
	ginDesc *ncclx.GinDescriptor,
) (*IKETBundleSummary, error) {
	if trace == nil {
		return nil, errors.New("cudacapture: nil IKET trace")
	}
	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudacapture: summarize IKET trace: %w", err)
	}
	if len(summaries) == 0 {
		return nil, errors.New("cudacapture: IKET trace has no regions")
	}

	var kernelName string
	if len(trace.Launches) > 0 {
		kernelName = trace.Launches[0].KernelName
	} else {
		for _, gls := range trace.GraphLaunches {
			if len(gls) > 0 {
				kernelName = gls[0].KernelName
				break
			}
		}
	}

	var totalRanges, totalMarkers int
	for _, s := range summaries {
		totalRanges += s.Ranges
		totalMarkers += s.Markers
	}

	var dagViolations int
	if dag != nil {
		_, violations, err := dag.CheckTrace(trace)
		if err != nil {
			return nil, fmt.Errorf("cudacapture: check IKET DAG: %w", err)
		}
		dagViolations = len(violations)
	}

	var pts []obsmodel.IKETRegionPoint
	if model != nil && len(work) > 0 {
		pts, err = model.EvaluateIKETTrace(trace, work)
		if err != nil {
			return nil, fmt.Errorf("cudacapture: evaluate IKET roofline: %w", err)
		}
	}

	hasGIN := false
	if ginDesc != nil {
		if _, err := ginDesc.Bytes(); err != nil {
			return nil, fmt.Errorf("cudacapture: validate GIN descriptor: %w", err)
		}
		hasGIN = true
	}

	return &IKETBundleSummary{
		KernelName:       kernelName,
		TotalRegions:     len(summaries),
		TotalRanges:      totalRanges,
		TotalMarkers:     totalMarkers,
		DAGViolations:    dagViolations,
		RooflinePoints:   pts,
		HasGINDescriptor: hasGIN,
	}, nil
}
