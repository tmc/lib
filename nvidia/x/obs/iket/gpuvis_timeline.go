package iket

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sort"

	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

// GPUVisTimelineFormat is the canonical format string for gpuvis timeline JSON exports.
const GPUVisTimelineFormat = "gpuvis.timeline.v1"

// GPUVisEvent models one span, instant marker, or metadata event in a gpuvis timeline JSON document.
type GPUVisEvent struct {
	Name  string         `json:"name"`
	Cat   string         `json:"cat,omitempty"`
	Ph    string         `json:"ph"` // "X" (complete span), "i" (instant marker), "M" (metadata)
	Ts    float64        `json:"ts"` // microsecond timestamp
	Dur   float64        `json:"dur,omitempty"`
	Pid   int            `json:"pid"`
	Tid   int            `json:"tid"`
	Args  map[string]any `json:"args,omitempty"`
	Cname string         `json:"cname,omitempty"`
}

// GPUVisTimeline models the top-level gpuvis timeline JSON export document.
type GPUVisTimeline struct {
	Format          string            `json:"format"`
	DisplayTimeUnit string            `json:"displayTimeUnit"`
	TraceEvents     []GPUVisEvent     `json:"traceEvents"`
	OtherData       map[string]string `json:"otherData,omitempty"`
}

// GPUVisTimeline builds an in-memory [GPUVisTimeline] from decoded spans and records in s.
func (s *FlightRingSnapshot) GPUVisTimeline() (*GPUVisTimeline, error) {
	if s == nil {
		return nil, errors.New("cudaflightrecorder: nil flight ring snapshot")
	}

	tl := &GPUVisTimeline{
		Format:          GPUVisTimelineFormat,
		DisplayTimeUnit: "ns",
		TraceEvents:     make([]GPUVisEvent, 0, len(s.Spans)+len(s.Records)+8),
		OtherData: map[string]string{
			"generator":     "cudaflightrecorder",
			"format":        GPUVisTimelineFormat,
			"ring_capacity": fmt.Sprintf("%d", s.Header.Capacity),
			"write_idx":     fmt.Sprintf("%d", s.Header.WriteIdx),
			"mode":          flightModeName(s.Config.Mode),
			"total_records": fmt.Sprintf("%d", len(s.Records)),
			"total_spans":   fmt.Sprintf("%d", len(s.Spans)),
			"overwritten":   fmt.Sprintf("%d", s.Overwritten),
		},
	}

	// 1. Process metadata: Root GPU process
	tl.TraceEvents = append(tl.TraceEvents, GPUVisEvent{
		Name: "process_name",
		Ph:   "M",
		Pid:  0,
		Tid:  0,
		Args: map[string]any{"name": "NVIDIA GPU Device"},
	})

	seenTid := make(map[int]bool)
	seenPid := make(map[int]bool)

	// Helper to register thread metadata for (SMID, CTAID)
	ensureThreadMeta := func(kernelID uint32, kernelName string, smid, ctaid uint32) (int, int) {
		pid := int(kernelID)
		if !seenPid[pid] {
			seenPid[pid] = true
			tl.TraceEvents = append(tl.TraceEvents, GPUVisEvent{
				Name: "process_name",
				Ph:   "M",
				Pid:  pid,
				Tid:  0,
				Args: map[string]any{"name": kernelName},
			})
		}

		tid := int(smid*1024 + ctaid)
		if !seenTid[tid] {
			seenTid[tid] = true
			tl.TraceEvents = append(tl.TraceEvents, GPUVisEvent{
				Name: "thread_name",
				Ph:   "M",
				Pid:  pid,
				Tid:  tid,
				Args: map[string]any{"name": fmt.Sprintf("SM %d CTA %d", smid, ctaid)},
			})
		}
		return pid, tid
	}

	pairedSeqs := make(map[uint64]bool)

	// 2. Emit paired spans ("ph": "X")
	for _, sp := range s.Spans {
		pairedSeqs[sp.EntrySeq] = true
		pairedSeqs[sp.ExitSeq] = true

		pid, tid := ensureThreadMeta(sp.KernelID, sp.KernelName, sp.SMID, sp.CTAID)
		durUs := float64(sp.DurationNs) / 1000.0
		tsUs := float64(sp.EntryNs) / 1000.0

		tl.TraceEvents = append(tl.TraceEvents, GPUVisEvent{
			Name: sp.KernelName,
			Cat:  "gpu,flight_record",
			Ph:   "X",
			Ts:   tsUs,
			Dur:  durUs,
			Pid:  pid,
			Tid:  tid,
			Args: map[string]any{
				"kernel_id":       sp.KernelID,
				"kernel_name":     sp.KernelName,
				"smid":            sp.SMID,
				"ctaid":           sp.CTAID,
				"entry_clock":     sp.EntryClock,
				"exit_clock":      sp.ExitClock,
				"duration_clocks": sp.DurationClocks,
				"duration_ns":     sp.DurationNs,
				"entry_seq":       sp.EntrySeq,
				"exit_seq":        sp.ExitSeq,
			},
		})
	}

	// 3. Emit standalone / unpaired / mark records ("ph": "i")
	for _, r := range s.Records {
		if pairedSeqs[r.Seq] {
			continue
		}
		pid, tid := ensureThreadMeta(r.KernelID, r.KernelName, r.SMID, r.CTAID)
		tsUs := float64(r.TimestampNs) / 1000.0

		tl.TraceEvents = append(tl.TraceEvents, GPUVisEvent{
			Name: fmt.Sprintf("%s:%s", r.KernelName, r.Kind),
			Cat:  "gpu,flight_record",
			Ph:   "i",
			Ts:   tsUs,
			Pid:  pid,
			Tid:  tid,
			Args: map[string]any{
				"kernel_id": r.KernelID,
				"kind":      r.Kind,
				"seq":       r.Seq,
				"clock":     r.Clock,
				"smid":      r.SMID,
				"ctaid":     r.CTAID,
				"flags":     r.Flags,
			},
		})
	}

	// Sort events deterministically: metadata first, then by timestamp, then by pid/tid
	sort.SliceStable(tl.TraceEvents, func(i, j int) bool {
		ei, ej := tl.TraceEvents[i], tl.TraceEvents[j]
		if (ei.Ph == "M") != (ej.Ph == "M") {
			return ei.Ph == "M"
		}
		if ei.Ts != ej.Ts {
			return ei.Ts < ej.Ts
		}
		if ei.Pid != ej.Pid {
			return ei.Pid < ej.Pid
		}
		return ei.Tid < ej.Tid
	})

	return tl, nil
}

// ExportGPUVisTimeline writes s formatted as a gpuvis timeline JSON document to w.
func ExportGPUVisTimeline(w io.Writer, s *FlightRingSnapshot) error {
	if s == nil {
		return errors.New("cudaflightrecorder: nil flight ring snapshot")
	}
	return s.ExportGPUVisTimeline(w)
}

// ExportGPUVisTimeline writes s formatted as a gpuvis timeline JSON document to w.
func (s *FlightRingSnapshot) ExportGPUVisTimeline(w io.Writer) error {
	if w == nil {
		return errors.New("cudaflightrecorder: nil writer")
	}
	tl, err := s.GPUVisTimeline()
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(tl); err != nil {
		return fmt.Errorf("cudaflightrecorder: encode gpuvis timeline JSON: %w", err)
	}
	return nil
}

// ExportGPUVisTimeline writes the timeline from b to w. If b.Files contains
// "gpuvis_timeline.json" or "timeline.gpuvis.json", it writes those bytes directly.
// If it contains "flight_ring.json", it decodes the snapshot and exports the timeline.
func (b *Bundle) ExportGPUVisTimeline(w io.Writer) error {
	if b == nil || w == nil {
		return errors.New("cudaflightrecorder: nil bundle or writer")
	}
	if raw, ok := b.Files["gpuvis_timeline.json"]; ok && len(raw) > 0 {
		_, err := w.Write(raw)
		return err
	}
	if raw, ok := b.Files["timeline.gpuvis.json"]; ok && len(raw) > 0 {
		_, err := w.Write(raw)
		return err
	}
	snap, err := b.FlightRingSnapshot()
	if err != nil {
		return fmt.Errorf("cudaflightrecorder: export gpuvis timeline from bundle: %w", err)
	}
	return snap.ExportGPUVisTimeline(w)
}

// GPUVisTimeline decodes and returns the [GPUVisTimeline] from b.
func (b *Bundle) GPUVisTimeline() (*GPUVisTimeline, error) {
	if b == nil {
		return nil, errors.New("cudaflightrecorder: nil bundle")
	}
	if raw, ok := b.Files["gpuvis_timeline.json"]; ok && len(raw) > 0 {
		return DecodeGPUVisTimeline(bytes.NewReader(raw))
	}
	if raw, ok := b.Files["timeline.gpuvis.json"]; ok && len(raw) > 0 {
		return DecodeGPUVisTimeline(bytes.NewReader(raw))
	}
	snap, err := b.FlightRingSnapshot()
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: get gpuvis timeline: %w", err)
	}
	return snap.GPUVisTimeline()
}

// DecodeGPUVisTimeline decodes and validates a [GPUVisTimeline] JSON stream from r.
func DecodeGPUVisTimeline(r io.Reader) (*GPUVisTimeline, error) {
	if r == nil {
		return nil, errors.New("cudaflightrecorder: nil reader")
	}
	var tl GPUVisTimeline
	if err := json.NewDecoder(r).Decode(&tl); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: decode gpuvis timeline: %w", err)
	}
	if tl.Format != GPUVisTimelineFormat && tl.Format != "gpuvis_timeline_json" {
		return nil, fmt.Errorf("cudaflightrecorder: invalid timeline format %q (want %q)", tl.Format, GPUVisTimelineFormat)
	}
	return &tl, nil
}

func flightModeName(mode uint32) string {
	switch mode {
	case iket.FlightModeOff:
		return "off"
	case iket.FlightModeEntryExit:
		return "entry_exit"
	case iket.FlightModeFull:
		return "full"
	default:
		return fmt.Sprintf("mode_%d", mode)
	}
}
