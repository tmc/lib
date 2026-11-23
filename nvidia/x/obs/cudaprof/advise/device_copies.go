package advise

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// auditDeviceCopies measures repeated device-to-device transfers in the
// retained activity timeline. A CUDA copy API's duration does not measure
// device copy time. Copy payload bytes do not measure DRAM transactions.
func auditDeviceCopies(cap *obsprofcore.Capture, report *Report, records timeline.Records) {
	status := capturefiles.Status(cap)
	if status["capture_success"] != true || status["run_completeness"] != "complete" ||
		status["dropped_records"] != float64(0) || records.CheckTimed() != nil ||
		len(records.Activities) == 0 {
		return
	}

	var copies int
	var payloadBytes uint64
	var all, other []timeline.Interval
	first := records.Activities[0]
	for _, activities := range [][]timeline.Activity{records.Activities, records.Graphs} {
		for _, a := range activities {
			if a.Journal != first.Journal || a.Device != first.Device {
				// Keep the interval unions in one process and device clock.
				return
			}
			if a.End <= a.Start {
				continue
			}
			interval := timeline.Interval{Start: uint64(a.Start), End: uint64(a.End)}
			all = append(all, interval)
			if a.Subtype != "memcpy" || cupti.ActivityMemcpyKind(a.CopyKind) != cupti.ActivityMemcpyKindDtod {
				// Include replay envelopes as blockers so incomplete node
				// coverage does not make a copy inside a replay look exposed.
				other = append(other, interval)
				continue
			}
			if a.Bytes > math.MaxUint64-payloadBytes {
				return
			}
			copies++
			payloadBytes += a.Bytes
		}
	}
	if copies < 2 {
		return
	}
	busy := timeline.Union(all)
	exclusive := busy - timeline.Union(other)
	if exclusive == 0 {
		return
	}
	share := 100 * float64(exclusive) / float64(busy)
	report.Items = append(report.Items, Item{
		Rule:            "device-copy-only",
		Severity:        SeverityCost,
		Category:        CategoryMemory,
		EvidenceLevel:   EvidenceObserved,
		DeviceTimeNanos: int64(exclusive),
		ShareOfProfile:  share,
		magnitude:       fmt.Sprintf("%.3f ms outside other activity", float64(exclusive)/1e6),
		Finding: fmt.Sprintf("%d timed device-to-device copies recorded %d payload bytes. %.3f ms ran outside other retained timed activities and graph replay envelopes (%.2f%% of the union of all retained timed activities and envelopes).",
			copies, payloadBytes, float64(exclusive)/1e6, share),
		ActionableRecommendation: "Trace the copied buffers to their producers and consumers. Where lifetimes permit, compare direct writes or batched copies on the same workload.",
		NextMeasurement:          "matched-window copy-only device time, end-to-end wall time, and unchanged output bytes",
		terms:                    []string{"memcpy"},
	})
}
