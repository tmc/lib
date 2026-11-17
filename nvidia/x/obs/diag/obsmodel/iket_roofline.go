package obsmodel

import (
	"errors"
	"fmt"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	"math/bits"
)

// RegionWork specifies the total floating-point operations and memory bytes
// transferred across all invocations of a named IKET region (or per invocation
// if PerInvocation is true).
type RegionWork struct {
	FLOPs         uint64
	Bytes         uint64
	PerInvocation bool
}

// IKETRegionPoint pairs an [iket.RegionSummary] with its evaluated
// [KernelPoint] against a [Model]'s device ceilings.
type IKETRegionPoint struct {
	Summary    iket.RegionSummary
	TotalFLOPs uint64
	TotalBytes uint64
	Point      KernelPoint
}

// EvaluateIKETTrace evaluates each timed region in trace that appears in work
// against m's ceiling, returning points in the deterministic lexicographic
// order of [iket.Trace.SummarizeRegions].
func (m *Model) EvaluateIKETTrace(trace *iket.Trace, work map[string]RegionWork) ([]IKETRegionPoint, error) {
	if m == nil {
		return nil, errors.New("cudaroofline: nil model")
	}
	if trace == nil {
		return nil, errors.New("cudaroofline: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return nil, fmt.Errorf("cudaroofline: validate IKET trace: %w", err)
	}
	if len(work) == 0 {
		return nil, errors.New("cudaroofline: empty work map")
	}

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudaroofline: summarize IKET regions: %w", err)
	}

	var pts []IKETRegionPoint
	for _, summary := range summaries {
		w, ok := work[summary.Name]
		if !ok {
			continue
		}
		if summary.TotalDurNs == 0 {
			return nil, fmt.Errorf("cudaroofline: region %q has zero total duration", summary.Name)
		}
		totalFLOPs := w.FLOPs
		totalBytes := w.Bytes
		if w.PerInvocation {
			invocations := uint64(summary.Ranges)
			if invocations == 0 {
				invocations = uint64(summary.Markers)
			}
			hiF, loF := bits.Mul64(w.FLOPs, invocations)
			if hiF != 0 {
				return nil, fmt.Errorf("cudaroofline: region %q total FLOPs overflow", summary.Name)
			}
			hiB, loB := bits.Mul64(w.Bytes, invocations)
			if hiB != 0 {
				return nil, fmt.Errorf("cudaroofline: region %q total bytes overflow", summary.Name)
			}
			totalFLOPs = loF
			totalBytes = loB
		}
		pt := m.Evaluate(summary.Name, totalFLOPs, totalBytes, summary.TotalDurNs)
		pts = append(pts, IKETRegionPoint{
			Summary:    summary,
			TotalFLOPs: totalFLOPs,
			TotalBytes: totalBytes,
			Point:      pt,
		})
	}

	if len(pts) == 0 {
		return nil, errors.New("cudaroofline: no matching IKET regions in work map")
	}
	return pts, nil
}

// KernelPoints extracts the [KernelPoint] slice from pts so callers can pass
// the result of [Model.EvaluateIKETTrace] directly to [Model.RenderSVG].
func KernelPoints(pts []IKETRegionPoint) []KernelPoint {
	out := make([]KernelPoint, len(pts))
	for i, p := range pts {
		out[i] = p.Point
	}
	return out
}
