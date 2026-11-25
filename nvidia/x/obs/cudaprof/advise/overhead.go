package advise

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"
	"text/tabwriter"
	"unicode"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// HighNodeRecordRatePerSec is the per-rank CUPTI record rate above which
	// node-level CUDA Graph tracing is flagged as high profiler overhead.
	HighNodeRecordRatePerSec = 100_000.0

	// ModerateRecordRatePerSec is the per-rank CUPTI record rate above which
	// profiler volume is flagged as moderate overhead.
	ModerateRecordRatePerSec = 50_000.0

	// HighBufferFillPct is the buffer-pool high-water mark percentage above
	// which pool pressure is flagged.
	HighBufferFillPct = 75.0

	// ModerateFlushTimePct is the share of capture duration spent in agent
	// flushes or buffer callbacks above which moderate tax is flagged.
	ModerateFlushTimePct = 5.0

	// HighFlushTimePct is the share of capture duration spent in agent flushes
	// or buffer callbacks above which high tax is flagged.
	HighFlushTimePct = 10.0
)

// OverheadOptions controls how [AnalyzeOverhead] reads journals and labels ranks.
type OverheadOptions struct {
	MaxRecords   int64
	JournalBytes int64
	// RankNames optionally overrides the label for a (process, generation) pair.
	RankNames map[[2]uint64]string
}

// OverheadBufferStats summarizes the agent's CUPTI activity buffer pool.
type OverheadBufferStats struct {
	Buffers       uint64  `json:"buffers,omitempty"`
	BufferBytes   uint64  `json:"buffer_bytes,omitempty"`
	TotalBytes    uint64  `json:"total_bytes,omitempty"`
	ResidentBytes uint64  `json:"resident_bytes,omitempty"`
	Granted       uint64  `json:"granted,omitempty"`
	Exhausted     uint64  `json:"exhausted,omitempty"`
	HighWater     uint64  `json:"high_water,omitempty"`
	Touched       uint64  `json:"touched,omitempty"`
	FillPct       float64 `json:"fill_pct,omitempty"`
}

// OverheadFlushStats summarizes cuptiActivityFlushAll timing for one rank.
type OverheadFlushStats struct {
	Count      uint64  `json:"count"`
	TotalNanos uint64  `json:"total_nanos"`
	MeanNanos  float64 `json:"mean_nanos"`
	MaxNanos   uint64  `json:"max_nanos"`
	// Source identifies the provenance of flush timing: "finalized", "diag",
	// "capture_range", or "unmeasured".
	Source string `json:"source,omitempty"`
}

// OverheadCallbackStats summarizes CUPTI buffer-completed callback timing.
type OverheadCallbackStats struct {
	Count      uint64  `json:"count,omitempty"`
	TotalNanos uint64  `json:"total_nanos,omitempty"`
	MeanNanos  float64 `json:"mean_nanos,omitempty"`
	MaxNanos   uint64  `json:"max_nanos,omitempty"`
}

// OverheadDrainStats summarizes the agent's journal drain and ring backpressure.
type OverheadDrainStats struct {
	Batches           uint64  `json:"batches,omitempty"`
	MaxBatch          uint64  `json:"max_batch,omitempty"`
	WriteTotalNanos   uint64  `json:"write_total_nanos,omitempty"`
	WriteMeanNanos    float64 `json:"write_mean_nanos,omitempty"`
	WriteMaxNanos     uint64  `json:"write_max_nanos,omitempty"`
	BackpressureWaits uint64  `json:"backpressure_waits,omitempty"`
	BackpressureNanos uint64  `json:"backpressure_nanos,omitempty"`
	BackpressureMaxNS uint64  `json:"backpressure_max_nanos,omitempty"`
}

// OverheadRank reports profiler overhead metrics for one process generation.
type OverheadRank struct {
	Rank       string `json:"rank"`
	Process    uint64 `json:"process,omitempty"`
	Generation uint64 `json:"generation,omitempty"`
	Journal    string `json:"journal,omitempty"`
	Command    string `json:"command,omitempty"`

	// GraphTraceMode is "node", "graph", "none", or "requested_unavailable".
	GraphTraceMode string `json:"graph_trace_mode"`
	APIRecordMode  string `json:"api_record_mode,omitempty"`
	HWTraceActive  bool   `json:"hw_trace_active,omitempty"`

	TotalRecords    uint64  `json:"total_records"`
	ActivityRecords uint64  `json:"activity_records"`
	GraphNodes      uint64  `json:"graph_nodes,omitempty"`
	GraphTraces     uint64  `json:"graph_traces,omitempty"`
	JournalBytes    int64   `json:"journal_bytes,omitempty"`
	DurationNanos   int64   `json:"duration_nanos"`
	DurationBasis   string  `json:"duration_basis,omitempty"`
	RecordsPerSec   float64 `json:"records_per_sec"`

	DroppedRecords uint64  `json:"dropped_records"`
	NativeDropped  uint64  `json:"native_dropped,omitempty"`
	QueueDropped   uint64  `json:"queue_dropped,omitempty"`
	DropRatePct    float64 `json:"drop_rate_pct"`

	Flush           OverheadFlushStats    `json:"flush"`
	FlushTimePct    float64               `json:"flush_time_pct,omitempty"`
	Callback        OverheadCallbackStats `json:"callback,omitempty"`
	CallbackTimePct float64               `json:"callback_time_pct,omitempty"`
	Drain           OverheadDrainStats    `json:"drain,omitempty"`
	Buffer          OverheadBufferStats   `json:"buffer,omitempty"`

	CUPTIOverheadNanos uint64 `json:"cupti_overhead_nanos,omitempty"`

	// TaxLevel classifies estimated profiler tax: "low", "moderate", or "high".
	TaxLevel string   `json:"tax_level"`
	Warnings []string `json:"warnings,omitempty"`
}

// OverheadSummary aggregates profiler overhead across all ranks in a capture.
type OverheadSummary struct {
	GraphTraceMode   string  `json:"graph_trace_mode"`
	RankCount        int     `json:"rank_count"`
	TotalRecords     uint64  `json:"total_records"`
	ActivityRecords  uint64  `json:"activity_records"`
	DurationNanos    int64   `json:"duration_nanos"`
	RecordsPerSec    float64 `json:"records_per_sec"`
	MaxRankRecPerSec float64 `json:"max_rank_records_per_sec"`
	DroppedRecords   uint64  `json:"dropped_records"`
	DropRatePct      float64 `json:"drop_rate_pct"`

	FlushCount      uint64  `json:"flush_count"`
	FlushTotalNanos uint64  `json:"flush_total_nanos"`
	FlushMeanNanos  float64 `json:"flush_mean_nanos"`
	FlushMaxNanos   uint64  `json:"flush_max_nanos"`
	FlushMaxPct     float64 `json:"flush_max_pct,omitempty"`

	CallbackCount      uint64  `json:"callback_count,omitempty"`
	CallbackTotalNanos uint64  `json:"callback_total_nanos,omitempty"`
	CallbackMaxNanos   uint64  `json:"callback_max_nanos,omitempty"`
	CallbackMaxPct     float64 `json:"callback_max_pct,omitempty"`

	BufferHighWaterMax  uint64  `json:"buffer_high_water_max,omitempty"`
	BufferFillMaxPct    float64 `json:"buffer_fill_max_pct,omitempty"`
	BufferExhausted     uint64  `json:"buffer_exhausted,omitempty"`
	ResidentBufferBytes uint64  `json:"resident_buffer_bytes,omitempty"`

	TaxLevel        string   `json:"tax_level"`
	Recommendations []string `json:"recommendations,omitempty"`
}

// OverheadReport is the per-capture profiler overhead report.
type OverheadReport struct {
	Capture string          `json:"capture,omitempty"`
	Ranks   []OverheadRank  `json:"ranks"`
	Summary OverheadSummary `json:"summary"`
}

type overheadCapability struct {
	GraphTraces     *bool  `json:"graph_traces"`
	GraphTraceMode  string `json:"graph_trace_mode"`
	APIRecordMode   string `json:"api_record_mode"`
	BufferBytes     uint64 `json:"buffer_bytes"`
	BufferCount     uint64 `json:"buffer_count"`
	FlushIntervalMS int64  `json:"flush_interval_ms"`
}

type overheadBufferPoolJSON struct {
	Buffers     uint64 `json:"buffers"`
	BufferBytes uint64 `json:"buffer_bytes"`
	Granted     uint64 `json:"granted"`
	Exhausted   uint64 `json:"exhausted"`
	HighWater   uint64 `json:"high_water"`
	Touched     uint64 `json:"touched"`
}

type overheadHWTraceJSON struct {
	Requested bool `json:"requested"`
	Active    bool `json:"active"`
}

type overheadFinalized struct {
	State             string                  `json:"state"`
	Activity          uint64                  `json:"activity"`
	Dropped           uint64                  `json:"dropped"`
	NativeDropped     uint64                  `json:"native_dropped"`
	QueueDropped      uint64                  `json:"queue_dropped"`
	Offered           uint64                  `json:"offered"`
	Retained          uint64                  `json:"retained"`
	BackpressureWaits uint64                  `json:"backpressure_waits"`
	BackpressureNanos uint64                  `json:"backpressure_nanos"`
	BackpressureMaxNS uint64                  `json:"backpressure_max_nanos"`
	DrainBatches      uint64                  `json:"drain_batches"`
	DrainMaxBatch     uint64                  `json:"drain_max_batch"`
	DrainWriteNanos   uint64                  `json:"drain_write_nanos"`
	DrainWriteMaxNS   uint64                  `json:"drain_write_max_nanos"`
	Callbacks         uint64                  `json:"callbacks"`
	CallbackNanos     uint64                  `json:"callback_nanos"`
	CallbackMaxNanos  uint64                  `json:"callback_max_nanos"`
	Flushes           *uint64                 `json:"flushes"`
	FlushNanos        uint64                  `json:"flush_nanos"`
	FlushMaxNanos     uint64                  `json:"flush_max_nanos"`
	BufferPool        *overheadBufferPoolJSON `json:"buffer_pool"`
	HWTrace           *overheadHWTraceJSON    `json:"hw_trace"`
}

type overheadActivity struct {
	Subtype    string `json:"subtype"`
	Valid      bool   `json:"valid"`
	Start      uint64 `json:"start"`
	End        uint64 `json:"end"`
	GraphID    uint32 `json:"graph_id"`
	FlushNanos uint64 `json:"flush_nanos"`
}

type overheadDiagRecord struct {
	Events [][]json.RawMessage `json:"events"`
}

// AnalyzeOverhead inspects cap's journals and capture-status.json to produce a
// per-rank and aggregate profiler overhead report. Unlike timeline.Journals, it
// accepts lossy and partial captures so dropped-record and buffer-pressure
// overhead can still be diagnosed.
func AnalyzeOverhead(cap *obsprofcore.Capture, opts OverheadOptions) (*OverheadReport, error) {
	if cap == nil {
		return nil, errors.New("overhead: nil capture")
	}
	maxRecords := opts.MaxRecords
	if maxRecords <= 0 {
		maxRecords = timeline.MaxRecords
	}
	journalBytes := opts.JournalBytes
	if journalBytes <= 0 {
		journalBytes = obsprofcore.MaxCaptureInputBytes
	}

	status := capturefiles.Status(cap)
	unselected, commands, statusDurationNS := parseOverheadStatusMeta(status)

	var journalNames []string
	for name := range cap.Files {
		if obsprofcore.IsJournalName(name) && !unselected[strings.TrimSuffix(name, obsprofcore.JournalGzipSuffix)] {
			journalNames = append(journalNames, name)
		}
	}
	sort.Strings(journalNames)

	var allRanks []OverheadRank
	var activeRanks []OverheadRank

	for _, name := range journalNames {
		rk, hasWork, err := decodeJournalOverhead(name, cap.Files[name], maxRecords, journalBytes, statusDurationNS)
		if err != nil {
			return nil, fmt.Errorf("overhead: %s: %w", name, err)
		}
		key := [2]uint64{rk.Process, rk.Generation}
		rk.Command = commands[key]
		allRanks = append(allRanks, rk)
		if hasWork {
			activeRanks = append(activeRanks, rk)
		}
	}

	ranks := activeRanks
	if len(ranks) == 0 {
		ranks = allRanks
	}

	// Fall back to capture-status.json when no journal members are embedded.
	if len(ranks) == 0 {
		if status == nil {
			return nil, errors.New("overhead: capture has neither journals nor capture-status.json")
		}
		ranks = []OverheadRank{overheadFromStatusOnly(status)}
	}

	slices.SortFunc(ranks, func(a, b OverheadRank) int {
		return cmp.Or(
			cmp.Compare(a.Process, b.Process),
			cmp.Compare(a.Generation, b.Generation),
			cmp.Compare(a.Journal, b.Journal),
		)
	})

	assignOverheadRankNames(ranks, opts.RankNames)
	for i := range ranks {
		classifyOverheadRank(&ranks[i])
	}

	summary := summarizeOverhead(ranks)
	return &OverheadReport{
		Ranks:   ranks,
		Summary: summary,
	}, nil
}

func parseOverheadStatusMeta(status map[string]any) (unselected map[string]bool, commands map[[2]uint64]string, durationNS int64) {
	unselected = make(map[string]bool)
	commands = make(map[[2]uint64]string)
	if status == nil {
		return unselected, commands, 0
	}
	if pc, ok := status["process_completeness"].(map[string]any); ok {
		if gens, ok := pc["generations"].([]any); ok {
			for _, raw := range gens {
				g, ok := raw.(map[string]any)
				if !ok {
					continue
				}
				pid := jsonUint64(g["process"])
				gen := jsonUint64(g["generation"])
				if cmd, ok := g["command"].(string); ok && cmd != "" {
					commands[[2]uint64{pid, gen}] = cmd
				}
				if sel, ok := g["selected"].(bool); ok && !sel {
					unselected[fmt.Sprintf("worker-process-%d-%d-%s", pid, gen, obsprofcore.JournalName)] = true
				}
			}
		}
	}
	if pr, ok := status["phase_receipt"].(map[string]any); ok {
		durationNS = int64(jsonUint64(pr["duration_nanos"]))
	}
	return unselected, commands, durationNS
}

func decodeJournalOverhead(name string, data []byte, maxRecords, maxBytes int64, fallbackDurationNS int64) (OverheadRank, bool, error) {
	reader, err := timeline.OpenJournal(data, maxBytes)
	if err != nil {
		return OverheadRank{}, false, err
	}
	defer reader.Close()

	limitsMax := uint32(math.MaxUint32)
	if maxRecords > 0 && maxRecords < math.MaxUint32 {
		limitsMax = uint32(maxRecords)
	}
	dec := wire.NewDecoder(reader, wire.Limits{MaxRecords: limitsMax})

	var (
		rk               = OverheadRank{Journal: name}
		capRec           overheadCapability
		hasCap           bool
		finRec           overheadFinalized
		hasFin           bool
		decodedRecords   uint64
		activityCount    uint64
		minActStart      uint64
		maxActEnd        uint64
		minRecTS         uint64
		maxRecTS         uint64
		diagFlushCount   uint64
		diagFlushTotal   uint64
		diagFlushMax     uint64
		rangeFlushCount  uint64
		rangeFlushTotal  uint64
		rangeFlushMax    uint64
		truncated        bool
		noCUDA           timeline.NoCUDA
		firstIdentity    = true
		mixedIdentity    bool
	)
	var bootstrapTS, finalizedTS uint64

	for {
		r, err := dec.Next()
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			if errors.Is(err, io.ErrUnexpectedEOF) {
				truncated = true
				break
			}
			return OverheadRank{}, false, fmt.Errorf("decode wire frame: %w", err)
		}
		decodedRecords++
		if firstIdentity {
			rk.Process = r.Process
			rk.Generation = r.Generation
			firstIdentity = false
		} else if rk.Process != r.Process || rk.Generation != r.Generation {
			mixedIdentity = true
		}
		if r.Timestamp > 0 {
			if minRecTS == 0 || r.Timestamp < minRecTS {
				minRecTS = r.Timestamp
			}
			if r.Timestamp > maxRecTS {
				maxRecTS = r.Timestamp
			}
		}

		switch r.Kind {
		case wire.KindBootstrap:
			if bootstrapTS == 0 {
				bootstrapTS = r.Timestamp
			}
		case wire.KindCapability:
			noCUDA.Observe(r.Kind, "", r.Payload)
			if json.Unmarshal(r.Payload, &capRec) == nil {
				hasCap = true
			}
		case wire.KindFailure:
			noCUDA.Observe(r.Kind, "", r.Payload)
		case wire.KindActivity:
			var act overheadActivity
			if json.Unmarshal(r.Payload, &act) == nil {
				noCUDA.Observe(r.Kind, act.Subtype, r.Payload)
				switch act.Subtype {
				case "device_active":
				case "capture_range":
					if act.FlushNanos > 0 {
						rangeFlushCount++
						rangeFlushTotal += act.FlushNanos
						if act.FlushNanos > rangeFlushMax {
							rangeFlushMax = act.FlushNanos
						}
					}
				case "overhead":
					activityCount++
					if act.Valid && act.End > act.Start {
						rk.CUPTIOverheadNanos += act.End - act.Start
					}
				default:
					activityCount++
					if act.Subtype == "graph_trace" {
						rk.GraphTraces++
					} else if act.GraphID != 0 {
						rk.GraphNodes++
					}
					if act.Valid && act.Start > 0 && act.End > act.Start {
						if minActStart == 0 || act.Start < minActStart {
							minActStart = act.Start
						}
						if act.End > maxActEnd {
							maxActEnd = act.End
						}
					}
				}
			}
		case wire.KindDiag:
			var diag overheadDiagRecord
			if json.Unmarshal(r.Payload, &diag) == nil {
				for _, ev := range diag.Events {
					if len(ev) < 3 {
						continue
					}
					var kind string
					if json.Unmarshal(ev[0], &kind) != nil || kind != "cupti_flush" {
						continue
					}
					var startNS, endNS uint64
					if json.Unmarshal(ev[1], &startNS) == nil && json.Unmarshal(ev[2], &endNS) == nil && endNS >= startNS {
						d := endNS - startNS
						diagFlushCount++
						diagFlushTotal += d
						if d > diagFlushMax {
							diagFlushMax = d
						}
					}
				}
			}
		case wire.KindFinalized:
			if json.Unmarshal(r.Payload, &finRec) == nil {
				hasFin = true
				finalizedTS = r.Timestamp
			}
		}
	}

	if mixedIdentity {
		rk.Process, rk.Generation = 0, 0
	}
	rk.JournalBytes = int64(len(data))

	// Graph trace mode.
	rk.GraphTraceMode = resolveGraphTraceMode(hasCap, capRec, rk.GraphNodes, rk.GraphTraces)
	if hasCap {
		rk.APIRecordMode = capRec.APIRecordMode
		rk.Buffer.Buffers = capRec.BufferCount
		rk.Buffer.BufferBytes = capRec.BufferBytes
	}

	// Records and drops.
	rk.ActivityRecords = activityCount
	if hasFin {
		if finRec.Activity > rk.ActivityRecords {
			rk.ActivityRecords = finRec.Activity
		}
		rk.DroppedRecords = finRec.Dropped
		rk.NativeDropped = finRec.NativeDropped
		rk.QueueDropped = finRec.QueueDropped
		switch {
		case finRec.Offered > 0:
			rk.TotalRecords = finRec.Offered
		case finRec.Retained > 0 || finRec.Dropped > 0:
			rk.TotalRecords = finRec.Retained + finRec.Dropped
		default:
			rk.TotalRecords = decodedRecords + finRec.Dropped
		}
		if finRec.HWTrace != nil {
			rk.HWTraceActive = finRec.HWTrace.Active
		}
		if finRec.Callbacks > 0 || finRec.CallbackNanos > 0 {
			rk.Callback = OverheadCallbackStats{
				Count:      finRec.Callbacks,
				TotalNanos: finRec.CallbackNanos,
				MaxNanos:   finRec.CallbackMaxNanos,
			}
			if finRec.Callbacks > 0 {
				rk.Callback.MeanNanos = float64(finRec.CallbackNanos) / float64(finRec.Callbacks)
			}
		}
		if finRec.DrainBatches > 0 || finRec.DrainWriteNanos > 0 || finRec.BackpressureWaits > 0 {
			rk.Drain = OverheadDrainStats{
				Batches:           finRec.DrainBatches,
				MaxBatch:          finRec.DrainMaxBatch,
				WriteTotalNanos:   finRec.DrainWriteNanos,
				WriteMaxNanos:     finRec.DrainWriteMaxNS,
				BackpressureWaits: finRec.BackpressureWaits,
				BackpressureNanos: finRec.BackpressureNanos,
				BackpressureMaxNS: finRec.BackpressureMaxNS,
			}
			if finRec.DrainBatches > 0 {
				rk.Drain.WriteMeanNanos = float64(finRec.DrainWriteNanos) / float64(finRec.DrainBatches)
			}
		}
		if finRec.BufferPool != nil {
			bp := finRec.BufferPool
			rk.Buffer.Buffers = bp.Buffers
			rk.Buffer.BufferBytes = bp.BufferBytes
			rk.Buffer.Granted = bp.Granted
			rk.Buffer.Exhausted = bp.Exhausted
			rk.Buffer.HighWater = bp.HighWater
			rk.Buffer.Touched = bp.Touched
		}
	} else {
		rk.TotalRecords = decodedRecords
		if truncated {
			rk.Warnings = append(rk.Warnings, "journal truncated before finalized record")
		} else if !noCUDA.Proven() {
			rk.Warnings = append(rk.Warnings, "journal missing finalized record; drop and flush totals may be incomplete")
		}
	}

	// Buffer derived fields.
	if rk.Buffer.Buffers > 0 && rk.Buffer.BufferBytes > 0 {
		rk.Buffer.TotalBytes = rk.Buffer.Buffers * rk.Buffer.BufferBytes
		rk.Buffer.ResidentBytes = rk.Buffer.Touched * rk.Buffer.BufferBytes
		rk.Buffer.FillPct = 100.0 * float64(rk.Buffer.HighWater) / float64(rk.Buffer.Buffers)
	}

	// Flush timing: prefer finalized counters, then diag spans, then capture_range flushes.
	switch {
	case hasFin && finRec.Flushes != nil:
		rk.Flush = OverheadFlushStats{
			Count:      *finRec.Flushes,
			TotalNanos: finRec.FlushNanos,
			MaxNanos:   finRec.FlushMaxNanos,
			Source:     "finalized",
		}
		if *finRec.Flushes > 0 {
			rk.Flush.MeanNanos = float64(finRec.FlushNanos) / float64(*finRec.Flushes)
		}
	case diagFlushCount > 0:
		rk.Flush = OverheadFlushStats{
			Count:      diagFlushCount,
			TotalNanos: diagFlushTotal,
			MeanNanos:  float64(diagFlushTotal) / float64(diagFlushCount),
			MaxNanos:   diagFlushMax,
			Source:     "diag",
		}
	case rangeFlushCount > 0:
		rk.Flush = OverheadFlushStats{
			Count:      rangeFlushCount,
			TotalNanos: rangeFlushTotal,
			MeanNanos:  float64(rangeFlushTotal) / float64(rangeFlushCount),
			MaxNanos:   rangeFlushMax,
			Source:     "capture_range",
		}
	default:
		rk.Flush.Source = "unmeasured"
	}

	// Finalized callback and flush totals span the agent's lifetime. Use
	// host timestamps for the same interval, since sparse GPU activity
	// can occupy only a small fraction of capture wall time.
	switch {
	case rk.Flush.Source == "capture_range" && fallbackDurationNS > 0:
		rk.DurationNanos, rk.DurationBasis = fallbackDurationNS, "phase_receipt"
	case bootstrapTS > 0 && finalizedTS > bootstrapTS && finalizedTS-bootstrapTS <= math.MaxInt64:
		rk.DurationNanos, rk.DurationBasis = int64(finalizedTS-bootstrapTS), "agent_wall"
	case fallbackDurationNS > 0:
		rk.DurationNanos, rk.DurationBasis = fallbackDurationNS, "phase_receipt"
	case maxActEnd > minActStart && maxActEnd-minActStart <= math.MaxInt64:
		rk.DurationNanos, rk.DurationBasis = int64(maxActEnd-minActStart), "device_span"
	case maxRecTS > minRecTS && maxRecTS-minRecTS <= math.MaxInt64:
		rk.DurationNanos, rk.DurationBasis = int64(maxRecTS-minRecTS), "journal_span"
	}
	if rk.DurationNanos > 0 && rk.TotalRecords > 0 {
		rk.RecordsPerSec = float64(rk.TotalRecords) / (float64(rk.DurationNanos) / 1e9)
	}
	if rk.DroppedRecords > 0 {
		denom := rk.TotalRecords
		if denom < rk.DroppedRecords {
			denom = rk.TotalRecords + rk.DroppedRecords
		}
		if denom > 0 {
			rk.DropRatePct = 100.0 * float64(rk.DroppedRecords) / float64(denom)
		}
	}

	hasWork := rk.ActivityRecords > 0 || rk.DroppedRecords > 0 || !noCUDA.Proven()
	if hasFin && rk.ActivityRecords == 0 && rk.DroppedRecords == 0 && finRec.State == "initialized_no_activity" {
		hasWork = false
	}
	return rk, hasWork, nil
}

func resolveGraphTraceMode(hasCap bool, capRec overheadCapability, graphNodes, graphTraces uint64) string {
	if hasCap {
		switch capRec.GraphTraceMode {
		case "node", "graph", "requested_unavailable":
			return capRec.GraphTraceMode
		}
		if capRec.GraphTraces != nil && *capRec.GraphTraces {
			return "graph"
		}
	}
	switch {
	case graphNodes > 0:
		return "node"
	case graphTraces > 0:
		return "graph"
	default:
		return "none"
	}
}

func overheadFromStatusOnly(status map[string]any) OverheadRank {
	rk := OverheadRank{
		Rank:           "capture",
		GraphTraceMode: "none",
		Flush:          OverheadFlushStats{Source: "unmeasured"},
	}
	rk.ActivityRecords = jsonUint64(status["activity_records"])
	rk.DroppedRecords = jsonUint64(status["dropped_records"])
	rk.TotalRecords = rk.ActivityRecords + rk.DroppedRecords
	if capMap, ok := status["capability"].(map[string]any); ok {
		if mode, ok := capMap["graph_trace_mode"].(string); ok && mode != "" {
			rk.GraphTraceMode = mode
		} else if gt, ok := capMap["graph_traces"].(bool); ok && gt {
			rk.GraphTraceMode = "graph"
		}
		if mode, ok := capMap["api_record_mode"].(string); ok {
			rk.APIRecordMode = mode
		}
		rk.Buffer.Buffers = jsonUint64(capMap["buffer_count"])
		rk.Buffer.BufferBytes = jsonUint64(capMap["buffer_bytes"])
	}
	if loss, ok := status["loss"].(map[string]any); ok {
		rk.NativeDropped = jsonUint64(loss["native_dropped"])
		rk.QueueDropped = jsonUint64(loss["queue_dropped"])
		if off := jsonUint64(loss["offered_records"]); off > 0 {
			rk.TotalRecords = off
		}
		if bp, ok := loss["buffer_pool"].(map[string]any); ok {
			rk.Buffer.Buffers = jsonUint64(bp["buffers"])
			rk.Buffer.BufferBytes = jsonUint64(bp["buffer_bytes"])
			rk.Buffer.Granted = jsonUint64(bp["granted"])
			rk.Buffer.Exhausted = jsonUint64(bp["exhausted"])
			rk.Buffer.HighWater = jsonUint64(bp["high_water"])
			rk.Buffer.Touched = jsonUint64(bp["touched"])
		}
	}
	if rk.Buffer.Buffers > 0 && rk.Buffer.BufferBytes > 0 {
		rk.Buffer.TotalBytes = rk.Buffer.Buffers * rk.Buffer.BufferBytes
		rk.Buffer.ResidentBytes = rk.Buffer.Touched * rk.Buffer.BufferBytes
		rk.Buffer.FillPct = 100.0 * float64(rk.Buffer.HighWater) / float64(rk.Buffer.Buffers)
	}
	if pr, ok := status["phase_receipt"].(map[string]any); ok {
		rk.DurationNanos = int64(jsonUint64(pr["duration_nanos"]))
		if rk.DurationNanos > 0 {
			rk.DurationBasis = "phase_receipt"
		}
	}
	if rk.DurationNanos > 0 && rk.TotalRecords > 0 {
		rk.RecordsPerSec = float64(rk.TotalRecords) / (float64(rk.DurationNanos) / 1e9)
	}
	if rk.DroppedRecords > 0 && rk.TotalRecords > 0 {
		rk.DropRatePct = 100.0 * float64(rk.DroppedRecords) / float64(rk.TotalRecords)
	}
	return rk
}

func assignOverheadRankNames(ranks []OverheadRank, overrides map[[2]uint64]string) {
	titleCounts := make(map[string]int, len(ranks))
	for _, r := range ranks {
		if isSingleTokenName(r.Command) {
			titleCounts[r.Command]++
		}
	}
	for i := range ranks {
		r := &ranks[i]
		key := [2]uint64{r.Process, r.Generation}
		if name, ok := overrides[key]; ok && name != "" {
			r.Rank = name
			continue
		}
		if r.Rank != "" {
			continue
		}
		switch {
		case isSingleTokenName(r.Command) && titleCounts[r.Command] == 1:
			r.Rank = r.Command
		case r.Process != 0 && r.Generation > 1:
			r.Rank = fmt.Sprintf("pid%d.%d", r.Process, r.Generation)
		case r.Process != 0:
			r.Rank = fmt.Sprintf("pid%d", r.Process)
		case r.Journal != "":
			r.Rank = r.Journal
		default:
			r.Rank = fmt.Sprintf("rank%d", i)
		}
	}
}

func isSingleTokenName(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func classifyOverheadRank(r *OverheadRank) {
	level := 0 // 0=low, 1=moderate, 2=high
	raise := func(l int) {
		if l > level {
			level = l
		}
	}

	if r.DroppedRecords > 0 {
		raise(2)
		r.Warnings = append(r.Warnings, fmt.Sprintf("dropped %d records (%.2f%%)", r.DroppedRecords, r.DropRatePct))
	}
	if r.Buffer.Exhausted > 0 {
		raise(2)
		r.Warnings = append(r.Warnings, fmt.Sprintf("buffer pool exhausted %d time(s) (%d/%d buffers high-water)", r.Buffer.Exhausted, r.Buffer.HighWater, r.Buffer.Buffers))
	} else if r.Buffer.FillPct >= HighBufferFillPct {
		raise(1)
		r.Warnings = append(r.Warnings, fmt.Sprintf("buffer pool high-water mark %.0f%% (%d/%d buffers)", r.Buffer.FillPct, r.Buffer.HighWater, r.Buffer.Buffers))
	}

	if r.GraphTraceMode == "node" && r.RecordsPerSec > HighNodeRecordRatePerSec {
		raise(2)
		r.Warnings = append(r.Warnings, fmt.Sprintf("high record rate (%.0f rec/s) in node graph-trace mode; use --graph-trace=graph for steady-state throughput", r.RecordsPerSec))
	} else if r.RecordsPerSec > ModerateRecordRatePerSec {
		raise(1)
		r.Warnings = append(r.Warnings, fmt.Sprintf("elevated record rate (%.0f rec/s)", r.RecordsPerSec))
	}

	if r.DurationNanos > 0 {
		if r.Flush.TotalNanos > 0 {
			r.FlushTimePct = 100.0 * float64(r.Flush.TotalNanos) / float64(r.DurationNanos)
			if r.FlushTimePct >= HighFlushTimePct {
				raise(2)
				r.Warnings = append(r.Warnings, fmt.Sprintf("agent flush time is %.1f%% of capture duration (%s / %s)",
					r.FlushTimePct, formatOverheadDuration(int64(r.Flush.TotalNanos)), formatOverheadDuration(r.DurationNanos)))
			} else if r.FlushTimePct >= ModerateFlushTimePct {
				raise(1)
				r.Warnings = append(r.Warnings, fmt.Sprintf("agent flush time is %.1f%% of capture duration (%s / %s)",
					r.FlushTimePct, formatOverheadDuration(int64(r.Flush.TotalNanos)), formatOverheadDuration(r.DurationNanos)))
			}
		}
		if r.Callback.TotalNanos > 0 {
			r.CallbackTimePct = 100.0 * float64(r.Callback.TotalNanos) / float64(r.DurationNanos)
			if r.CallbackTimePct >= HighFlushTimePct {
				raise(2)
				r.Warnings = append(r.Warnings, fmt.Sprintf("CUPTI buffer callback time is %.1f%% of capture duration (%s / %s)",
					r.CallbackTimePct, formatOverheadDuration(int64(r.Callback.TotalNanos)), formatOverheadDuration(r.DurationNanos)))
			} else if r.CallbackTimePct >= ModerateFlushTimePct {
				raise(1)
				r.Warnings = append(r.Warnings, fmt.Sprintf("CUPTI buffer callback time is %.1f%% of capture duration (%s / %s)",
					r.CallbackTimePct, formatOverheadDuration(int64(r.Callback.TotalNanos)), formatOverheadDuration(r.DurationNanos)))
			}
		}
	}

	if r.Drain.BackpressureWaits > 0 {
		raise(1)
		r.Warnings = append(r.Warnings, fmt.Sprintf("drain ring backpressure: %d wait(s), max %.2f ms", r.Drain.BackpressureWaits, float64(r.Drain.BackpressureMaxNS)/1e6))
	}

	switch level {
	case 2:
		r.TaxLevel = "high"
	case 1:
		r.TaxLevel = "moderate"
	default:
		r.TaxLevel = "low"
	}
}

func summarizeOverhead(ranks []OverheadRank) OverheadSummary {
	s := OverheadSummary{
		RankCount: len(ranks),
		TaxLevel:  "low",
	}
	modes := make(map[string]bool)
	var (
		hasHighNodeRate bool
		maxNodeRate     float64
		hasHighFlush    bool
		hasHighCallback bool
		hasBackpressure bool
		hasHighBufFill  bool
	)
	for _, r := range ranks {
		if r.GraphTraceMode != "" {
			modes[r.GraphTraceMode] = true
		}
		s.TotalRecords += r.TotalRecords
		s.ActivityRecords += r.ActivityRecords
		s.DroppedRecords += r.DroppedRecords
		if r.DurationNanos > s.DurationNanos {
			s.DurationNanos = r.DurationNanos
		}
		if r.RecordsPerSec > s.MaxRankRecPerSec {
			s.MaxRankRecPerSec = r.RecordsPerSec
		}
		s.FlushCount += r.Flush.Count
		s.FlushTotalNanos += r.Flush.TotalNanos
		if r.Flush.MaxNanos > s.FlushMaxNanos {
			s.FlushMaxNanos = r.Flush.MaxNanos
		}
		s.CallbackCount += r.Callback.Count
		s.CallbackTotalNanos += r.Callback.TotalNanos
		if r.Callback.MaxNanos > s.CallbackMaxNanos {
			s.CallbackMaxNanos = r.Callback.MaxNanos
		}
		if r.Buffer.HighWater > s.BufferHighWaterMax {
			s.BufferHighWaterMax = r.Buffer.HighWater
		}
		if r.Buffer.FillPct > s.BufferFillMaxPct {
			s.BufferFillMaxPct = r.Buffer.FillPct
		}
		s.BufferExhausted += r.Buffer.Exhausted
		s.ResidentBufferBytes += r.Buffer.ResidentBytes

		if taxSeverity(r.TaxLevel) > taxSeverity(s.TaxLevel) {
			s.TaxLevel = r.TaxLevel
		}
		if r.GraphTraceMode == "node" && r.RecordsPerSec > HighNodeRecordRatePerSec {
			hasHighNodeRate = true
			if r.RecordsPerSec > maxNodeRate {
				maxNodeRate = r.RecordsPerSec
			}
		}
		if r.DurationNanos > 0 {
			flushPct := 100.0 * float64(r.Flush.TotalNanos) / float64(r.DurationNanos)
			if flushPct > s.FlushMaxPct {
				s.FlushMaxPct = flushPct
			}
			if flushPct >= ModerateFlushTimePct {
				hasHighFlush = true
			}
			cbPct := 100.0 * float64(r.Callback.TotalNanos) / float64(r.DurationNanos)
			if cbPct > s.CallbackMaxPct {
				s.CallbackMaxPct = cbPct
			}
			if cbPct >= ModerateFlushTimePct {
				hasHighCallback = true
			}
		}
		if r.Drain.BackpressureWaits > 0 {
			hasBackpressure = true
		}
		if r.Buffer.FillPct >= HighBufferFillPct {
			hasHighBufFill = true
		}
	}

	switch len(modes) {
	case 0:
		s.GraphTraceMode = "none"
	case 1:
		for m := range modes {
			s.GraphTraceMode = m
		}
	default:
		s.GraphTraceMode = "mixed"
	}

	if s.DurationNanos > 0 && s.TotalRecords > 0 {
		s.RecordsPerSec = float64(s.TotalRecords) / (float64(s.DurationNanos) / 1e9)
	}
	if s.DroppedRecords > 0 && s.TotalRecords > 0 {
		s.DropRatePct = 100.0 * float64(s.DroppedRecords) / float64(s.TotalRecords)
	}
	if s.FlushCount > 0 {
		s.FlushMeanNanos = float64(s.FlushTotalNanos) / float64(s.FlushCount)
	}

	if hasHighNodeRate {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("high CUPTI record rate (up to %.0f rec/s per rank) in node graph-trace mode: pass --graph-trace=graph for steady-state throughput", maxNodeRate))
	}
	if s.DroppedRecords > 0 {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("capture dropped %d record(s) (%.2f%%): increase --buffer-pool or reduce volume with --graph-trace=graph / --api-activity=false", s.DroppedRecords, s.DropRatePct))
	}
	if s.BufferExhausted > 0 {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("CUPTI activity buffer pool exhausted %d time(s) (peak %.0f%% fill): increase --buffer-pool", s.BufferExhausted, s.BufferFillMaxPct))
	} else if hasHighBufFill {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("CUPTI activity buffer pool peaked at %.0f%% fill: consider increasing --buffer-pool for headroom", s.BufferFillMaxPct))
	}
	if hasHighFlush {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("agent flush overhead reached %.1f%% of capture duration: reduce record volume with --graph-trace=graph or --api-activity=false", s.FlushMaxPct))
	}
	if hasHighCallback {
		s.Recommendations = append(s.Recommendations,
			fmt.Sprintf("CUPTI buffer callback time reached %.1f%% of capture duration (%s cumulative across %d callback(s)): reduce record volume with --graph-trace=graph or --api-activity=false",
				s.CallbackMaxPct, formatOverheadDuration(int64(s.CallbackTotalNanos)), s.CallbackCount))
	}
	if hasBackpressure {
		s.Recommendations = append(s.Recommendations,
			"drain ring experienced backpressure waits: reduce record rate or write journals to faster local storage (tmpfs/NVMe)")
	}
	return s
}

func taxSeverity(level string) int {
	switch level {
	case "high":
		return 2
	case "moderate":
		return 1
	default:
		return 0
	}
}

func jsonUint64(v any) uint64 {
	switch n := v.(type) {
	case float64:
		if n < 0 {
			return 0
		}
		return uint64(n)
	case int64:
		if n < 0 {
			return 0
		}
		return uint64(n)
	case uint64:
		return n
	case json.Number:
		u, _ := n.Int64()
		if u < 0 {
			return 0
		}
		return uint64(u)
	default:
		return 0
	}
}

// FormatOverheadTable writes r as an aligned text table followed by aggregate
// metrics and recommendations.
func FormatOverheadTable(w io.Writer, r *OverheadReport) error {
	if r == nil {
		return errors.New("overhead: nil report")
	}
	if r.Capture != "" {
		fmt.Fprintf(w, "capture %s\n", r.Capture)
	}
	fmt.Fprintf(w, "graph_trace_mode=%s  ranks=%d  tax=%s\n\n", r.Summary.GraphTraceMode, r.Summary.RankCount, r.Summary.TaxLevel)

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "RANK\tPID\tMODE\tRECORDS\tDURATION\tREC/S\tDROPPED\tDROP%\tFLUSHES\tFLUSH_TOT\tFLUSH%\tFLUSH_MEAN\tFLUSH_MAX\tBUF_FILL\tTAX")
	for _, rk := range r.Ranks {
		pidStr := "-"
		if rk.Process != 0 {
			pidStr = fmt.Sprintf("%d", rk.Process)
		}
		bufStr := "-"
		if rk.Buffer.Buffers > 0 {
			bufStr = fmt.Sprintf("%d/%d (%.0f%%)", rk.Buffer.HighWater, rk.Buffer.Buffers, rk.Buffer.FillPct)
		}
		flushCnt, flushTot, flushMean, flushMax := formatFlushColumns(rk.Flush)
		flushPct := "-"
		if flushTot != "-" {
			if rk.DurationNanos > 0 {
				flushPct = fmt.Sprintf("%.1f%%", rk.FlushTimePct)
			} else if rk.Flush.TotalNanos == 0 {
				flushPct = "0.0%"
			}
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%s\t%.0f\t%d\t%.2f%%\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			rk.Rank,
			pidStr,
			rk.GraphTraceMode,
			rk.TotalRecords,
			formatOverheadDuration(rk.DurationNanos),
			rk.RecordsPerSec,
			rk.DroppedRecords,
			rk.DropRatePct,
			flushCnt,
			flushTot,
			flushPct,
			flushMean,
			flushMax,
			bufStr,
			rk.TaxLevel,
		)
	}

	s := r.Summary
	totBuf := "-"
	if s.BufferHighWaterMax > 0 || s.BufferFillMaxPct > 0 {
		totBuf = fmt.Sprintf("max %.0f%%", s.BufferFillMaxPct)
	}
	totFlushCnt, totFlushTot, totFlushPct, totFlushMean, totFlushMax := "-", "-", "-", "-", "-"
	if s.FlushCount > 0 {
		totFlushCnt = fmt.Sprintf("%d", s.FlushCount)
		totFlushTot = formatOverheadDuration(int64(s.FlushTotalNanos))
		if s.DurationNanos > 0 {
			if s.RankCount > 1 {
				totFlushPct = fmt.Sprintf("max %.1f%%", s.FlushMaxPct)
			} else {
				totFlushPct = fmt.Sprintf("%.1f%%", s.FlushMaxPct)
			}
		}
		totFlushMean = formatOverheadDuration(int64(s.FlushMeanNanos))
		totFlushMax = formatOverheadDuration(int64(s.FlushMaxNanos))
	}
	fmt.Fprintf(tw, "TOTAL\t-\t%s\t%d\t%s\t%.0f\t%d\t%.2f%%\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
		s.GraphTraceMode,
		s.TotalRecords,
		formatOverheadDuration(s.DurationNanos),
		s.RecordsPerSec,
		s.DroppedRecords,
		s.DropRatePct,
		totFlushCnt,
		totFlushTot,
		totFlushPct,
		totFlushMean,
		totFlushMax,
		totBuf,
		s.TaxLevel,
	)
	if err := tw.Flush(); err != nil {
		return err
	}

	if s.CallbackCount > 0 || s.CallbackTotalNanos > 0 {
		fmt.Fprintf(w, "\ncallbacks: %d total, %s cumulative, max %s (peak rank %.1f%% of duration)\n",
			s.CallbackCount,
			formatOverheadDuration(int64(s.CallbackTotalNanos)),
			formatOverheadDuration(int64(s.CallbackMaxNanos)),
			s.CallbackMaxPct)
	}

	if len(s.Recommendations) > 0 {
		fmt.Fprintln(w, "\nRecommendations:")
		for _, rec := range s.Recommendations {
			fmt.Fprintf(w, "  - %s\n", rec)
		}
	}
	return nil
}

func formatFlushColumns(f OverheadFlushStats) (cnt, tot, mean, maxStr string) {
	if f.Source == "unmeasured" || (f.Count == 0 && f.TotalNanos == 0) {
		if f.Source == "finalized" {
			return "0", "0 ns", "0 ns", "0 ns"
		}
		return "-", "-", "-", "-"
	}
	return fmt.Sprintf("%d", f.Count),
		formatOverheadDuration(int64(f.TotalNanos)),
		formatOverheadDuration(int64(f.MeanNanos)),
		formatOverheadDuration(int64(f.MaxNanos))
}

func formatOverheadDuration(ns int64) string {
	switch {
	case ns <= 0:
		return "0 ns"
	case ns >= 1_000_000_000:
		return fmt.Sprintf("%.3f s", float64(ns)/1e9)
	case ns >= 1_000_000:
		return fmt.Sprintf("%.2f ms", float64(ns)/1e6)
	case ns >= 1_000:
		return fmt.Sprintf("%.1f us", float64(ns)/1e3)
	default:
		return fmt.Sprintf("%d ns", ns)
	}
}
