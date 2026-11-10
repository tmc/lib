package iket

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// ErrInvertedStageSpan reports that an IKET stage range has an end timestamp
// earlier than its start timestamp (either in device ticks or calibrated
// host nanoseconds). It aliases [cudaotlp.ErrInvertedStageSpan].
var ErrInvertedStageSpan = cudaotlp.ErrInvertedStageSpan

// StageSpan is a single calibrated IKET stage interval on a (SM, CTA/block, warp),
// aliasing [cudaotlp.StageSpan].
type StageSpan = cudaotlp.StageSpan

// OTLPSpan is one OpenTelemetry trace span, aliasing [cudaotlp.Span].
type OTLPSpan = cudaotlp.Span

// OTLPStageSummary aggregates per-stage latency percentiles, warp skew, and
// critical-path share across an IKET trace, aliasing [cudaotlp.StageSummary].
type OTLPStageSummary = cudaotlp.StageSummary

// OTLPOptions configures OTLP child span synthesis for an IKET trace,
// aliasing [cudaotlp.IKETOptions].
type OTLPOptions = cudaotlp.IKETOptions

// OTLPEdge links a consumer stage span to its producer stage span,
// aliasing [cudaotlp.IKETEdge].
type OTLPEdge = cudaotlp.IKETEdge

// OTLPEdges returns the edges of d at scope, for [OTLPOptions].Edges.
func (d *DAG) OTLPEdges(scope DAGScope) []OTLPEdge {
	out := make([]OTLPEdge, len(d.Edges))
	for i, e := range d.Edges {
		out[i] = OTLPEdge{FromStage: e.Source, ToStage: e.Target, Scope: string(scope)}
	}
	return out
}

// StageSpans extracts all stage ranges from tr (across both Launches and
// GraphLaunches in deterministic order), applies cal when non-nil, and returns
// the resulting [StageSpan] slice. Any range with EndTs < StartTs or calibrated
// EndNs < StartNs fails closed with [ErrInvertedStageSpan].
func StageSpans(tr *Trace, cal *ClockCalibration, tickResolutionNs uint64) ([]StageSpan, error) {
	if tr == nil {
		return nil, errors.New("iket: nil trace")
	}
	hasCal := false
	var c ClockCalibration
	if cal != nil && (cal.Scale != 0 || cal.HostBaseNs != 0 || cal.DeviceBaseNs != 0 || cal.Rank != 0) {
		if err := cal.Validate(); err != nil {
			return nil, err
		}
		c = *cal
		hasCal = true
	}
	tickRes := tickResolutionNs
	if tickRes == 0 {
		tickRes = tr.ResolveTimerResolutionNs()
	}
	if tickRes == 0 {
		tickRes = cudaotlp.DefaultGlobaltimerResolutionNs
	}

	allLaunches := tr.orderedAllLaunches()
	var out []StageSpan
	for li, l := range allLaunches {
		for ri, r := range l.Ranges {
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(tr.StringTable) {
				return nil, fmt.Errorf("iket: launch[%d] range[%d] rangeNameIdx %d out of range [0, %d)",
					li, ri, r.RangeNameIdx, len(tr.StringTable))
			}
			stageName := tr.StringTable[r.RangeNameIdx]
			if r.EndTs < r.StartTs {
				return nil, fmt.Errorf("%w: launch[%d] range[%d] stage %q endTs %d < startTs %d",
					ErrInvertedStageSpan, li, ri, stageName, r.EndTs, r.StartTs)
			}
			locIdx := r.PrimaryLocIdx()
			if locIdx < 0 || locIdx >= len(tr.LocationTable) {
				return nil, fmt.Errorf("iket: launch[%d] range[%d] locIdx %d out of range [0, %d)",
					li, ri, locIdx, len(tr.LocationTable))
			}
			loc := tr.LocationTable[locIdx]
			blockID := loc.CTAID[0]
			if blockID == 0 && loc.BlockX != 0 {
				blockID = loc.BlockX
			}
			rank := loc.Rank
			if hasCal && rank == 0 && c.Rank > 0 {
				rank = c.Rank
			}

			startNs, endNs := r.StartTs, r.EndTs
			if hasCal {
				startNs = c.MapTimestamp(r.StartTs)
				endNs = c.MapTimestamp(r.EndTs)
			}
			if endNs < startNs {
				return nil, fmt.Errorf("%w: launch[%d] range[%d] stage %q calibrated end %d < start %d",
					ErrInvertedStageSpan, li, ri, stageName, endNs, startNs)
			}
			durNs := endNs - startNs
			unresolved := tickRes > 0 && durNs < cudaotlp.UnresolvedStageMultiplier*tickRes

			out = append(out, StageSpan{
				StageName:        stageName,
				RegionID:         r.RangeNameIdx,
				StartTick:        r.StartTs,
				EndTick:          r.EndTs,
				StartNs:          startNs,
				EndNs:            endNs,
				DurationNs:       durNs,
				Cycles:           r.Cycles,
				SMID:             loc.SMID,
				WarpID:           loc.WarpID,
				BlockID:          blockID,
				Rank:             rank,
				TickResolutionNs: tickRes,
				Unresolved:       unresolved,
			})
		}
	}
	return out, nil
}

func validateTraceForOTLP(tr *Trace) error {
	if tr == nil {
		return errors.New("iket: nil trace")
	}
	for li, l := range tr.orderedAllLaunches() {
		for ri, r := range l.Ranges {
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(tr.StringTable) {
				return fmt.Errorf("iket: launch[%d] range[%d] rangeNameIdx %d out of range [0, %d)",
					li, ri, r.RangeNameIdx, len(tr.StringTable))
			}
			stageName := tr.StringTable[r.RangeNameIdx]
			if r.EndTs < r.StartTs {
				return fmt.Errorf("%w: launch[%d] range[%d] stage %q endTs %d < startTs %d",
					ErrInvertedStageSpan, li, ri, stageName, r.EndTs, r.StartTs)
			}
			locIdx := r.PrimaryLocIdx()
			if locIdx < 0 || locIdx >= len(tr.LocationTable) {
				return fmt.Errorf("iket: launch[%d] range[%d] locIdx %d out of range [0, %d)",
					li, ri, locIdx, len(tr.LocationTable))
			}
		}
	}
	return nil
}

// TraceToOTLPSpans converts tr into OTLP child spans nested under
// parentKernelSpanID with span_kind="iket_stage" and per-stage summaries
// by delegating to [cudaotlp.IKETChildSpans]. Any inverted stage range fails
// closed with [ErrInvertedStageSpan].
func TraceToOTLPSpans(traceID, parentKernelSpanID string, tr *Trace, cal *ClockCalibration, opts *OTLPOptions) ([]OTLPSpan, []OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, nil, err
	}
	tr.ResolveTimerResolutionNs()
	var calArg any
	if cal != nil {
		calArg = *cal
	}
	return cudaotlp.IKETChildSpans(traceID, parentKernelSpanID, tr, calArg, opts)
}

// AppendOTLPSpans converts tr into OTLP child spans nested under
// parentKernelSpanID and appends them to spans by delegating to
// [cudaotlp.AppendIKETChildSpans].
func AppendOTLPSpans(spans []OTLPSpan, parentKernelSpanID string, tr *Trace, cal *ClockCalibration, opts *OTLPOptions) ([]OTLPSpan, []OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, nil, err
	}
	tr.ResolveTimerResolutionNs()
	var calArg any
	if cal != nil {
		calArg = *cal
	}
	return cudaotlp.AppendIKETChildSpans(spans, parentKernelSpanID, tr, calArg, opts)
}

// SummarizeOTLPStages computes per-stage latency percentiles (p50, p99), warp
// skew, critical-path share, and the <4x tick resolution unresolved flag for tr
// via [cudaotlp.SummarizeIKETStages].
func SummarizeOTLPStages(tr *Trace, opts *OTLPOptions) ([]OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, err
	}
	tr.ResolveTimerResolutionNs()
	return cudaotlp.SummarizeIKETStages(tr, opts)
}
