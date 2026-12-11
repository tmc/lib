package egservecmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// PerfettoIKETTrackName is the named Perfetto track emitted into /v1/flight/trace.json
// when a live or captured *iket.Trace is attached to EGServer.
const PerfettoIKETTrackName = "IKET Stages"

const tidIKETStages = 5

// FlightTraceDocument is the top-level JSON document emitted by
// GET /v1/flight/trace.json when an IKET trace is merged, carrying Perfetto
// traceEvents alongside the L3 per-GPU tracing_overhead metadata.
type FlightTraceDocument struct {
	TraceEvents     []autotune.ChromeTraceEvent `json:"traceEvents"`
	DisplayTimeUnit string                      `json:"displayTimeUnit,omitempty"`
	TracingOverhead *IKETTracingOverhead        `json:"tracing_overhead,omitempty"`
}

// ExportFlightTraceJSON writes /v1/flight/trace.json to w. When no IKET trace
// is attached, it writes byte-identical host/CUPTI telemetry via
// s.telemetry.ExportChromeTraceJSON(w). When an *iket.Trace is attached, it
// calibrates the trace using iket.MergeMultiRankTraces and merges the stage
// ranges onto the named Perfetto track ("IKET Stages") alongside the existing
// host/CUPTI events.
func (s *EGServer) ExportFlightTraceJSON(w io.Writer) error {
	if s == nil || s.telemetry == nil {
		return errors.New("egserve: nil server or telemetry recorder")
	}
	if w == nil {
		return errors.New("egserve: nil writer")
	}
	trace, cal, _ := s.currentIKETTraceAndCalibration()
	if trace == nil || len(trace.Launches) == 0 {
		return s.telemetry.ExportChromeTraceJSON(w)
	}

	rank := max(cal.Rank, 0)
	cal.Rank = rank
	if cal.Scale == 0 {
		cal.Scale = 1.0
	}
	calibrated, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{rank: trace},
		map[int]iket.ClockCalibration{rank: cal},
	)
	if err != nil {
		calibrated, err = iket.CalibrateTrace(trace, cal)
		if err != nil {
			calibrated = trace
		}
	}

	events := s.telemetry.Events()
	events = append(events, autotune.ChromeTraceEvent{
		Name: "thread_name",
		Cat:  "__metadata",
		Ph:   "M",
		Pid:  1,
		Tid:  tidIKETStages,
		Args: map[string]any{
			"name": PerfettoIKETTrackName,
		},
	})

	for _, launch := range calibrated.Launches {
		for _, r := range launch.Ranges {
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(calibrated.StringTable) {
				continue
			}
			stageName := calibrated.StringTable[r.RangeNameIdx]
			var durNs uint64
			if r.EndTs > r.StartTs {
				durNs = r.EndTs - r.StartTs
			}
			tsUs := float64(r.StartTs) / 1000.0
			durUs := max(float64(durNs)/1000.0, 0.001)

			var loc iket.Location
			locIdx := r.PrimaryLocIdx()
			if locIdx >= 0 && locIdx < len(calibrated.LocationTable) {
				loc = calibrated.LocationTable[locIdx]
			}
			events = append(events, autotune.ChromeTraceEvent{
				Name: stageName,
				Cat:  "iket.stage",
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  tidIKETStages,
				Args: map[string]any{
					"track":               PerfettoIKETTrackName,
					"stage":               stageName,
					"kernel":              launch.KernelName,
					"sm_id":               loc.SMID,
					"warp_id":             loc.WarpID,
					"cta_id":              loc.CTAID,
					"rank":                loc.Rank,
					"calibrated_start_ns": r.StartTs,
					"calibrated_end_ns":   r.EndTs,
					"duration_ns":         durNs,
				},
			})
		}
	}

	doc := FlightTraceDocument{
		TraceEvents:     events,
		DisplayTimeUnit: "ns",
		TracingOverhead: s.l3TracingOverhead(),
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

func (s *EGServer) handleFlightTraceIKET(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if err := s.ExportFlightTraceJSON(w); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

// ValidateLiveViewUsefulnessGate verifies that a live-view JSON payload carries
// non-empty L3 tracing_overhead metadata for at least one valid SM architecture
// and that no stage marked "unresolved (<4 ticks)" prints numeric iket_median_ns
// or iket_p99_ns durations.
func ValidateLiveViewUsefulnessGate(rawJSON []byte) error {
	var envelope struct {
		TracingOverhead *IKETTracingOverhead    `json:"tracing_overhead"`
		Stages          []AnnotatedStageSummary `json:"stages"`
	}
	if err := json.Unmarshal(rawJSON, &envelope); err != nil {
		return fmt.Errorf("egserve: decode live view JSON: %w", err)
	}
	if envelope.TracingOverhead == nil {
		return errors.New("egserve: live view payload missing tracing_overhead metadata")
	}
	ov := envelope.TracingOverhead
	if strings.TrimSpace(ov.Banner) == "" {
		return errors.New("egserve: tracing_overhead has empty banner")
	}
	if len(ov.PerGPU) == 0 {
		return errors.New("egserve: tracing_overhead has no per_gpu entries")
	}
	for arch, metrics := range ov.PerGPU {
		if _, err := cuda.ParseSM(arch); err != nil {
			return fmt.Errorf("egserve: tracing_overhead invalid SM key %q: %w", arch, err)
		}
		if metrics.Bench16RangeDeltaNs <= 0 || metrics.Megakernel3StageDeltaNs <= 0 || metrics.TickResolutionNs <= 0 {
			return fmt.Errorf("egserve: tracing_overhead invalid %s L3 metrics: %+v", arch, metrics)
		}
	}
	for _, st := range envelope.Stages {
		if st.IKETResolutionStatus == IKETUnresolvedStatus {
			if st.IKETMedianNs != nil || st.IKETP99Ns != nil {
				return fmt.Errorf("egserve: stage %q marked %q must omit iket_median_ns and iket_p99_ns",
					st.StageName, st.IKETResolutionStatus)
			}
		}
	}
	return nil
}
