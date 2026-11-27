package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

type pairedTPGPUVisTimeline struct {
	Format      string                `json:"format"`
	OtherData   map[string]string     `json:"otherData"`
	TraceEvents []pairedTPGPUVisEvent `json:"traceEvents"`
}

type pairedTPGPUVisEvent struct {
	Name       string          `json:"name"`
	Category   string          `json:"cat"`
	Phase      string          `json:"ph"`
	StartUS    float64         `json:"ts"`
	DurationUS float64         `json:"dur"`
	PID        int             `json:"pid"`
	TID        int             `json:"tid"`
	Args       json.RawMessage `json:"args"`
}

type pairedTPGPUVisCoverage struct {
	IKETTPstep            gpuvisIntervalCoverage `json:"iket_tp_step"`
	LibNCCLHostSubmission gpuvisIntervalCoverage `json:"libnccl_host_submission"`
}

// Counts refer only to the input timeline in this arm of the pair. A loss
// counter is nil when the corresponding producer evidence was not retained.
type gpuvisIntervalCoverage struct {
	Status   string  `json:"status"`
	Reason   string  `json:"reason,omitempty"`
	Measured int     `json:"measured_intervals"`
	Failed   int     `json:"failed_intervals,omitempty"`
	Zero     int     `json:"zero_duration_intervals,omitempty"`
	Lost     *uint64 `json:"lost_records,omitempty"`
}

func (t pairedTPGPUVisTimeline) coverage(rank serveTPGPUVisRank) (pairedTPGPUVisCoverage, error) {
	step, err := t.iketStepCoverage(rank)
	if err != nil {
		return pairedTPGPUVisCoverage{}, err
	}
	nccl, err := t.libNCCLCoverage(rank)
	if err != nil {
		return pairedTPGPUVisCoverage{}, err
	}
	return pairedTPGPUVisCoverage{IKETTPstep: step, LibNCCLHostSubmission: nccl}, nil
}

func (t pairedTPGPUVisTimeline) iketStepCoverage(rank serveTPGPUVisRank) (gpuvisIntervalCoverage, error) {
	if t.OtherData["generator"] != "cudaflightrecorder" || t.OtherData["mode"] != "entry_exit" {
		return gpuvisIntervalCoverage{Status: "missing", Reason: "no TP step ring metadata"}, nil
	}
	status := gpuvisIntervalCoverage{}
	count, err := t.counts("ring_capacity", "write_idx", "total_records", "total_spans", "overwritten")
	if err != nil {
		return status, fmt.Errorf("IKET TP steps: %w", err)
	}
	capacity, writes, records, spans, lost := count[0], count[1], count[2], count[3], count[4]
	if capacity < 2 || capacity%2 != 0 || records != min(writes, capacity) ||
		lost != writes-records || records%2 != 0 || spans != records/2 {
		return status, errors.New("IKET TP step ring counters disagree")
	}
	status.Lost = &lost
	seen := make(map[uint64]bool)
	for _, e := range t.TraceEvents {
		if e.Phase != "X" || e.Category != "gpu,flight_record" || e.Name != "TP step" {
			continue
		}
		var a struct {
			KernelID       uint32  `json:"kernel_id"`
			KernelName     string  `json:"kernel_name"`
			EntryClock     uint64  `json:"entry_clock"`
			ExitClock      uint64  `json:"exit_clock"`
			DurationClocks *uint64 `json:"duration_clocks"`
			DurationNS     *uint64 `json:"duration_ns"`
			EntrySeq       *uint64 `json:"entry_seq"`
			ExitSeq        *uint64 `json:"exit_seq"`
		}
		if err := json.Unmarshal(e.Args, &a); err != nil {
			return status, fmt.Errorf("IKET TP step interval: %w", err)
		}
		if !e.inside(rank) || e.PID != serveTPGPUVisStepID || e.TID != 0 || a.KernelID != serveTPGPUVisStepID ||
			a.KernelName != e.Name || a.EntryClock == 0 || a.ExitClock < a.EntryClock ||
			a.DurationClocks == nil || *a.DurationClocks != a.ExitClock-a.EntryClock ||
			a.DurationNS == nil || e.DurationUS != float64(*a.DurationNS)/1000 ||
			a.EntrySeq == nil || a.ExitSeq == nil || *a.EntrySeq < lost || *a.EntrySeq%2 != 0 ||
			*a.ExitSeq == 0 || *a.ExitSeq-1 != *a.EntrySeq || *a.ExitSeq >= writes || seen[*a.EntrySeq] {
			return status, errors.New("invalid IKET TP step interval")
		}
		seen[*a.EntrySeq] = true
		if e.DurationUS == 0 {
			status.Zero++
		} else {
			status.Measured++
		}
	}
	if uint64(len(seen)) != spans {
		return status, errors.New("IKET TP step interval count disagrees with the ring")
	}
	return status.classify("no positive-duration IKET TP steps retained"), nil
}

func (t pairedTPGPUVisTimeline) libNCCLCoverage(rank serveTPGPUVisRank) (gpuvisIntervalCoverage, error) {
	status := gpuvisIntervalCoverage{}
	_, hasHost := t.OtherData["host_submission_count"]
	_, hasHostLoss := t.OtherData["host_dropped_submission_count"]
	_, hasLibNCCL := t.OtherData["nccl_submission_count"]
	_, legacy := t.OtherData["nccl_dropped_submission_count"]
	if !hasHost && !hasHostLoss && legacy {
		// Older exporters called every peer or library launch "NCCL",
		// with no transport field to distinguish the underlying API.
		return gpuvisIntervalCoverage{Status: "missing", Reason: "legacy host submissions do not identify their transport"}, nil
	}
	if !hasHost && !hasHostLoss && !hasLibNCCL {
		return gpuvisIntervalCoverage{Status: "missing", Reason: "no host submission observer metadata"}, nil
	}
	count, err := t.counts("host_submission_count", "host_dropped_submission_count")
	if err != nil {
		return status, fmt.Errorf("host submissions: %w", err)
	}
	retained, lost := count[0], count[1]
	status.Lost = &lost
	var wantLibNCCL uint64
	if hasLibNCCL {
		count, err := t.counts("nccl_submission_count")
		if err != nil {
			return status, fmt.Errorf("libNCCL submissions: %w", err)
		}
		wantLibNCCL = count[0]
	}
	var host, libnccl uint64
	for _, e := range t.TraceEvents {
		isLabelled := e.Name == "NCCL submission" || e.Category == "host,nccl"
		if e.Phase != "X" || e.PID != -1 {
			if isLabelled {
				return status, errors.New("libNCCL event is not a host submission interval")
			}
			continue
		}
		host++
		var a struct {
			Transport     ncclx.SubmissionTransport `json:"transport"`
			Operation     ncclx.Operation           `json:"operation"`
			Rank          *int                      `json:"rank"`
			Ordinal       *int                      `json:"device_ordinal"`
			Failed        *bool                     `json:"failed"`
			UncertaintyNS *int64                    `json:"clock_uncertainty_ns"`
		}
		if err := json.Unmarshal(e.Args, &a); err != nil {
			return status, fmt.Errorf("host submission interval: %w", err)
		}
		if !isLabelled && a.Transport != ncclx.TransportLibNCCL {
			continue
		}
		if e.Category != "host,nccl" || e.Name != "NCCL submission" || a.Transport != ncclx.TransportLibNCCL ||
			a.Operation != ncclx.AllReduce || a.Rank == nil || *a.Rank != rank.Rank || e.TID != rank.Rank ||
			a.Ordinal == nil || *a.Ordinal != rank.Ordinal || a.UncertaintyNS == nil || *a.UncertaintyNS < 0 ||
			a.Failed == nil || !e.inside(rank) {
			return status, errors.New("invalid libNCCL host submission interval")
		}
		libnccl++
		switch {
		case *a.Failed:
			status.Failed++
		case e.DurationUS == 0:
			status.Zero++
		default:
			status.Measured++
		}
	}
	if host != retained || libnccl != wantLibNCCL {
		return status, errors.New("host or libNCCL interval count disagrees with observer metadata")
	}
	return status.classify("no successful positive-duration libNCCL host submissions retained"), nil
}

func (t pairedTPGPUVisTimeline) counts(keys ...string) ([]uint64, error) {
	out := make([]uint64, len(keys))
	for i, key := range keys {
		value, err := strconv.ParseUint(t.OtherData[key], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid timeline %s: %w", key, err)
		}
		out[i] = value
	}
	return out, nil
}

func (e pairedTPGPUVisEvent) inside(rank serveTPGPUVisRank) bool {
	// Chrome trace timestamps are microseconds even when displayTimeUnit is
	// "ns". Allow one representable rounding step when adding duration.
	start, end := float64(rank.StartNS)/1000, float64(rank.EndNS)/1000
	return e.StartUS >= start && e.StartUS <= end && e.DurationUS >= 0 &&
		e.StartUS+e.DurationUS <= math.Nextafter(end, math.Inf(1))
}

func (s gpuvisIntervalCoverage) classify(missing string) gpuvisIntervalCoverage {
	switch {
	case s.Measured == 0:
		s.Status, s.Reason = "missing", missing
	case s.Failed != 0 || s.Zero != 0 || (s.Lost != nil && *s.Lost != 0):
		s.Status, s.Reason = "partial", "some producer intervals failed, had zero duration or were lost"
	default:
		s.Status = "measured"
	}
	return s
}
