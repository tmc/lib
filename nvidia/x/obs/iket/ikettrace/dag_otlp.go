package ikettrace

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

const (
	defaultGlobaltimerResolutionNs uint64 = 32
	unresolvedStageMultiplier      uint64 = 4
)

// ErrInvertedStageSpan reports that an IKET stage range or OTLP span has an
// end timestamp earlier than its start timestamp.
var ErrInvertedStageSpan = otlp.ErrInvertedStageSpan

// StageSpan is a single calibrated IKET stage interval on a (SM, CTA/block, warp).
type StageSpan struct {
	StageName        string `json:"stage_name"`
	RegionID         int    `json:"region_id"`
	StartTick        uint64 `json:"start_tick"`
	EndTick          uint64 `json:"end_tick"`
	StartNs          uint64 `json:"start_ns"`
	EndNs            uint64 `json:"end_ns"`
	DurationNs       uint64 `json:"duration_ns"`
	Cycles           uint64 `json:"cycles,omitempty"`
	SMID             int    `json:"sm_id"`
	WarpID           int    `json:"warp_id"`
	BlockID          int    `json:"block_id"`
	Rank             int    `json:"rank"`
	TickResolutionNs uint64 `json:"tick_resolution_ns"`
	Unresolved       bool   `json:"unresolved"`
}

// OTLPEdge links a consumer stage span to its producer stage span.
type OTLPEdge struct {
	FromStage string `json:"from_stage"`
	ToStage   string `json:"to_stage"`
	Scope     string `json:"scope,omitempty"`
}

// OTLPEdges returns the edges of d at scope.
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
		tickRes = defaultGlobaltimerResolutionNs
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
			unresolved := tickRes > 0 && durNs < unresolvedStageMultiplier*tickRes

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
