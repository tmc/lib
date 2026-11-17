package iket

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
)

// ErrInvertedStageSpan reports that an IKET stage range has an end timestamp
// earlier than its start timestamp.
var ErrInvertedStageSpan = ikettrace.ErrInvertedStageSpan

// StageSpan is a single calibrated IKET stage interval on a (SM, CTA/block, warp).
type StageSpan = ikettrace.StageSpan

// StageSpans extracts all stage ranges from tr, applies cal when non-nil, and
// returns the resulting [StageSpan] slice.
func StageSpans(tr *Trace, cal *ClockCalibration, tickResolutionNs uint64) ([]StageSpan, error) {
	return ikettrace.StageSpans(tr, cal, tickResolutionNs)
}

// OTLPSpan is one OpenTelemetry trace span.
type OTLPSpan = obsotlp.Span

// OTLPStageSummary aggregates per-stage latency percentiles, warp skew, and
// critical-path share across an IKET trace.
type OTLPStageSummary = obsotlp.StageSummary

// OTLPOptions configures OTLP child span synthesis for an IKET trace.
type OTLPOptions = obsotlp.IKETOptions

func validateTraceForOTLP(tr *Trace) error {
	if tr == nil {
		return errors.New("iket: nil trace")
	}
	for li, l := range tr.OrderedAllLaunches() {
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
// parentKernelSpanID with span_kind="iket_stage" and per-stage summaries.
// Any inverted stage range fails closed with [ErrInvertedStageSpan].
func TraceToOTLPSpans(traceID, parentKernelSpanID string, tr *Trace, cal *ClockCalibration, opts *OTLPOptions) ([]OTLPSpan, []OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, nil, err
	}
	tr.ResolveTimerResolutionNs()
	var calArg any
	if cal != nil {
		calArg = *cal
	}
	return obsotlp.IKETChildSpans(traceID, parentKernelSpanID, tr, calArg, opts)
}

// AppendOTLPSpans converts tr into OTLP child spans nested under
// parentKernelSpanID and appends them to spans.
func AppendOTLPSpans(spans []OTLPSpan, parentKernelSpanID string, tr *Trace, cal *ClockCalibration, opts *OTLPOptions) ([]OTLPSpan, []OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, nil, err
	}
	tr.ResolveTimerResolutionNs()
	var calArg any
	if cal != nil {
		calArg = *cal
	}
	return obsotlp.AppendIKETChildSpans(spans, parentKernelSpanID, tr, calArg, opts)
}

// SummarizeOTLPStages computes per-stage latency percentiles (p50, p99), warp
// skew, critical-path share, and the <4x tick resolution unresolved flag for tr.
func SummarizeOTLPStages(tr *Trace, opts *OTLPOptions) ([]OTLPStageSummary, error) {
	if err := validateTraceForOTLP(tr); err != nil {
		return nil, err
	}
	tr.ResolveTimerResolutionNs()
	return obsotlp.SummarizeIKETStages(tr, opts)
}
