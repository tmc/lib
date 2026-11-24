package advise

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// IKETRankCollective summarizes measured IKET spin vs active transfer time
// inside collective kernels for one rank.
type IKETRankCollective struct {
	Rank             string  `json:"rank"`
	JoinedLaunches   int     `json:"joined_launches"`
	GridIDMatches    int     `json:"grid_id_matches,omitempty"`
	FallbackMatches  int     `json:"fallback_matches,omitempty"`
	SpinNanos        int64   `json:"spin_nanos"`
	TransferNanos    int64   `json:"transfer_nanos"`
	SpinPct          float64 `json:"spin_pct"`
	DominantSpinRank bool    `json:"dominant_spin_rank,omitempty"`
}

// IKETCollectiveSummary aggregates per-rank measured in-kernel spin vs
// transfer/active durations joined from IKET traces on collective kernels.
type IKETCollectiveSummary struct {
	RanksWithIKET      int                  `json:"ranks_with_iket"`
	JoinedLaunches     int                  `json:"joined_launches"`
	GridIDMatches      int                  `json:"grid_id_matches,omitempty"`
	FallbackMatches    int                  `json:"fallback_matches,omitempty"`
	TotalSpinNanos     int64                `json:"total_spin_nanos"`
	TotalTransferNanos int64                `json:"total_transfer_nanos"`
	MeanSpinNanos      int64                `json:"mean_spin_nanos"`
	MeanTransferNanos  int64                `json:"mean_transfer_nanos"`
	SpinPct            float64              `json:"spin_pct"`
	Kernels            []string             `json:"kernels,omitempty"`
	Ranks              []IKETRankCollective `json:"ranks"`
}

func iketSpinPct(spinNanos, transferNanos int64) float64 {
	total := spinNanos + transferNanos
	if total <= 0 {
		return 0
	}
	return float64(spinNanos) / float64(total) * 100
}

type evGridKey struct {
	name  string
	start uint64
	end   uint64
}

type captureGridIDs struct {
	bySpan map[evGridKey]int
	byCorr map[uint32]int
}

func (g captureGridIDs) lookup(ev timeline.Event) int {
	if id := g.bySpan[evGridKey{name: ev.Name, start: ev.Start, end: ev.End}]; id > 0 {
		return id
	}
	if ev.Correlation != 0 {
		if id := g.byCorr[ev.Correlation]; id > 0 {
			return id
		}
	}
	return 0
}

// extractCaptureGridIDs reads optional CUPTI grid_id labels from a capture's
// pprof samples or JSON activity files.
func extractCaptureGridIDs(cap *obsprofcore.Capture) captureGridIDs {
	out := captureGridIDs{
		bySpan: make(map[evGridKey]int),
		byCorr: make(map[uint32]int),
	}
	if cap == nil {
		return out
	}
	if cap.Profile != nil {
		for _, s := range cap.Profile.Sample {
			var gridID int
			if len(s.NumLabel["grid_id"]) > 0 && s.NumLabel["grid_id"][0] > 0 {
				gridID = int(s.NumLabel["grid_id"][0])
			} else if len(s.Label["grid_id"]) > 0 {
				if n, err := strconv.Atoi(strings.TrimSpace(s.Label["grid_id"][0])); err == nil && n > 0 {
					gridID = n
				}
			}
			if gridID <= 0 {
				continue
			}
			var startNs, endNs uint64
			if len(s.NumLabel["start"]) > 0 && s.NumLabel["start"][0] > 0 {
				startNs = uint64(s.NumLabel["start"][0])
			} else if len(s.Label["start"]) > 0 {
				startNs, _ = strconv.ParseUint(s.Label["start"][0], 10, 64)
			}
			if len(s.NumLabel["end"]) > 0 && s.NumLabel["end"][0] > 0 {
				endNs = uint64(s.NumLabel["end"][0])
			} else if len(s.Label["end"]) > 0 {
				endNs, _ = strconv.ParseUint(s.Label["end"][0], 10, 64)
			}
			name := ""
			if len(s.Label["name"]) > 0 {
				name = s.Label["name"][0]
			} else if len(s.Label["kernel"]) > 0 {
				name = s.Label["kernel"][0]
			} else if len(s.Location) > 0 && len(s.Location[0].Line) > 0 && s.Location[0].Line[0].Function != nil {
				name = s.Location[0].Line[0].Function.Name
			}
			if name != "" && endNs > startNs {
				out.bySpan[evGridKey{name: name, start: startNs, end: endNs}] = gridID
			}
			if corr := timeline.SampleCorrelation(s); corr != 0 {
				out.byCorr[corr] = gridID
			}
		}
	}
	for _, fname := range []string{"capture-status.json", "status.json", "activities.json", "trace.json"} {
		data, ok := cap.Files[fname]
		if !ok || len(data) == 0 {
			continue
		}
		var raw any
		if json.Unmarshal(data, &raw) != nil {
			continue
		}
		var items []any
		switch v := raw.(type) {
		case []any:
			items = v
		case map[string]any:
			if acts, ok := v["activities"].([]any); ok {
				items = acts
			} else if status, ok := v["status"].(map[string]any); ok {
				if acts, ok := status["activities"].([]any); ok {
					items = acts
				}
			}
		}
		for _, item := range items {
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			var gridID int
			if g, ok := m["grid_id"].(float64); ok && g > 0 {
				gridID = int(g)
			} else if g, ok := m["gridId"].(float64); ok && g > 0 {
				gridID = int(g)
			}
			if gridID <= 0 {
				continue
			}
			name, _ := m["name"].(string)
			start, _ := m["start"].(float64)
			end, _ := m["end"].(float64)
			if name != "" && start > 0 && end > start {
				out.bySpan[evGridKey{name: name, start: uint64(start), end: uint64(end)}] = gridID
			}
			if corr, ok := m["correlation"].(float64); ok && corr > 0 {
				out.byCorr[uint32(corr)] = gridID
			}
		}
	}
	return out
}

func iketKernelNamesMatch(evName, launchName string) bool {
	if evName == "" || launchName == "" {
		return false
	}
	if evName == launchName {
		return true
	}
	return cleanKernelName(evName) == cleanKernelName(launchName)
}

func isIKETMetaStage(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	return lower == "" ||
		strings.Contains(lower, "overflow") ||
		strings.Contains(lower, "dropped") ||
		strings.Contains(lower, "smem_flush") ||
		lower == "max_events_per_warp" ||
		lower == "maxeventsperwarp" ||
		lower == "max_ts_per_warp"
}

// isIKETSpinStage reports whether an IKET stage name represents in-kernel
// synchronization spin or peer-arrival waiting rather than active transfer or
// compute work.
func isIKETSpinStage(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	for _, kw := range []string{"spin", "wait", "poll", "barrier", "arrive", "stall", "idle"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	// Match standalone "sync" tokens (e.g. "peer_sync", "sync") without
	// matching "async" (e.g. "tma_async_load").
	for _, tok := range strings.FieldsFunc(lower, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	}) {
		if tok == "sync" {
			return true
		}
	}
	return false
}

// measureIKETLaunchSpinTransfer computes wall-clock spin and transfer/active
// durations (in nanoseconds) for one joined IKET launch by merging intervals
// across warps so multi-warp launches are not overcounted.
func measureIKETLaunchSpinTransfer(trace *iket.Trace, launch iket.Launch, ev timeline.Event) (spinNs, transferNs uint64, ok bool) {
	if trace == nil || len(launch.Ranges) == 0 {
		return 0, 0, false
	}
	var spinIvs, transferIvs []interval
	for _, r := range launch.Ranges {
		if r.EndTs <= r.StartTs {
			continue
		}
		if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(trace.StringTable) {
			continue
		}
		stageName := trace.StringTable[r.RangeNameIdx]
		if isIKETMetaStage(stageName) {
			continue
		}
		iv := interval{start: r.StartTs, end: r.EndTs}
		if isIKETSpinStage(stageName) {
			spinIvs = append(spinIvs, iv)
		} else {
			transferIvs = append(transferIvs, iv)
		}
	}
	if len(spinIvs) == 0 && len(transferIvs) == 0 {
		return 0, 0, false
	}
	spinNs = total(union(spinIvs))
	transferNs = total(union(transferIvs))

	// If the launch instrumented only spin ranges and no explicit transfer
	// ranges, derive active transfer time from the launch wall span.
	if len(transferIvs) == 0 && spinNs > 0 {
		var wallNs uint64
		if len(launch.WarpLifetimes) > 0 {
			var lifeIvs []interval
			for _, wl := range launch.WarpLifetimes {
				if wl.EndTs > wl.StartTs {
					lifeIvs = append(lifeIvs, interval{start: wl.StartTs, end: wl.EndTs})
				}
			}
			wallNs = total(union(lifeIvs))
		}
		if wallNs == 0 && ev.End > ev.Start {
			wallNs = ev.End - ev.Start
		}
		if wallNs > spinNs {
			transferNs = wallNs - spinNs
		}
	}
	return spinNs, transferNs, true
}

// analyzeMultiRankIKET joins per-rank IKET traces against each rank's
// collective kernel events on (rank, kernel name, grid id), falling back to
// positional kernel-name matching when grid id is 0 or absent on either side.
// It updates sums[i].IKET* fields in place and returns a summary and structured
// finding when at least one collective launch joins.
func analyzeMultiRankIKET(ranks []Rank, allStreams []map[uint32][]timeline.Event, sums []RankSummary) (*IKETCollectiveSummary, *Item) {
	if len(ranks) < 2 {
		return nil, nil
	}
	summary := &IKETCollectiveSummary{
		Ranks: make([]IKETRankCollective, len(ranks)),
	}
	kernelSet := make(map[string]bool)

	for i, r := range ranks {
		summary.Ranks[i] = IKETRankCollective{Rank: r.Name}
		_, trace, _, err := loadIKETFromCapture(r.Capture)
		if err != nil || trace == nil {
			continue
		}
		launches := orderedIKETLaunches(trace)
		if len(launches) == 0 {
			continue
		}

		// Collect collective kernel events on this rank (already filtered by r.Keep).
		var collEvs []timeline.Event
		for _, evs := range allStreams[i] {
			for _, ev := range evs {
				if ev.End <= ev.Start || commKind(ev) == "" {
					continue
				}
				if ev.Subtype != "" && !strings.EqualFold(ev.Subtype, "kernel") {
					continue
				}
				collEvs = append(collEvs, ev)
			}
		}
		if len(collEvs) == 0 {
			continue
		}
		sort.Slice(collEvs, func(a, b int) bool {
			if collEvs[a].Start != collEvs[b].Start {
				return collEvs[a].Start < collEvs[b].Start
			}
			if collEvs[a].End != collEvs[b].End {
				return collEvs[a].End < collEvs[b].End
			}
			return collEvs[a].Name < collEvs[b].Name
		})

		gridIDs := extractCaptureGridIDs(r.Capture)
		evGridID := make([]int, len(collEvs))
		for idx, ev := range collEvs {
			evGridID[idx] = gridIDs.lookup(ev)
		}

		evMatched := make([]bool, len(collEvs))
		launchUsed := make([]bool, len(launches))

		type joinedPair struct {
			ev     timeline.Event
			launch iket.Launch
			byGrid bool
		}
		var joined []joinedPair

		// Pass 1: exact (rank, kernel name, grid id) join when both sides carry a non-zero grid id.
		for ei, ev := range collEvs {
			eg := evGridID[ei]
			if eg <= 0 {
				continue
			}
			for li, l := range launches {
				if launchUsed[li] || l.GridID <= 0 || l.GridID != eg {
					continue
				}
				if !iketKernelNamesMatch(ev.Name, l.KernelName) {
					continue
				}
				evMatched[ei] = true
				launchUsed[li] = true
				joined = append(joined, joinedPair{ev: ev, launch: l, byGrid: true})
				break
			}
		}

		// Pass 2: fallback positional join by kernel name when grid id is 0 or absent on either side.
		for ei, ev := range collEvs {
			if evMatched[ei] {
				continue
			}
			eg := evGridID[ei]
			for li, l := range launches {
				if launchUsed[li] {
					continue
				}
				// Do not cross-join when both sides carry explicit, distinct grid IDs.
				if eg > 0 && l.GridID > 0 && eg != l.GridID {
					continue
				}
				if !iketKernelNamesMatch(ev.Name, l.KernelName) {
					continue
				}
				evMatched[ei] = true
				launchUsed[li] = true
				joined = append(joined, joinedPair{ev: ev, launch: l, byGrid: false})
				break
			}
		}

		var rankSpin, rankTransfer int64
		var rankJoined, rankGridMatches, rankFallbackMatches int
		for _, pair := range joined {
			spinNs, transferNs, ok := measureIKETLaunchSpinTransfer(trace, pair.launch, pair.ev)
			if !ok {
				continue
			}
			rankSpin += int64(spinNs)
			rankTransfer += int64(transferNs)
			rankJoined++
			if pair.byGrid {
				rankGridMatches++
			} else {
				rankFallbackMatches++
			}
			kernelSet[cleanKernelName(pair.ev.Name)] = true
		}

		if rankJoined == 0 {
			continue
		}
		summary.RanksWithIKET++
		summary.JoinedLaunches += rankJoined
		summary.GridIDMatches += rankGridMatches
		summary.FallbackMatches += rankFallbackMatches
		summary.TotalSpinNanos += rankSpin
		summary.TotalTransferNanos += rankTransfer

		summary.Ranks[i] = IKETRankCollective{
			Rank:            r.Name,
			JoinedLaunches:  rankJoined,
			GridIDMatches:   rankGridMatches,
			FallbackMatches: rankFallbackMatches,
			SpinNanos:       rankSpin,
			TransferNanos:   rankTransfer,
			SpinPct:         iketSpinPct(rankSpin, rankTransfer),
		}
		if i < len(sums) {
			sums[i].IKETSpinNanos = rankSpin
			sums[i].IKETTransferNanos = rankTransfer
			sums[i].IKETLaunches = rankJoined
		}
	}

	if summary.JoinedLaunches == 0 {
		return nil, nil
	}

	summary.MeanSpinNanos = summary.TotalSpinNanos / int64(summary.RanksWithIKET)
	summary.MeanTransferNanos = summary.TotalTransferNanos / int64(summary.RanksWithIKET)
	summary.SpinPct = iketSpinPct(summary.TotalSpinNanos, summary.TotalTransferNanos)

	kernels := make([]string, 0, len(kernelSet))
	for k := range kernelSet {
		kernels = append(kernels, k)
	}
	sort.Strings(kernels)
	summary.Kernels = kernels

	maxSpinIdx, minSpinIdx := -1, -1
	for i := range summary.Ranks {
		if summary.Ranks[i].JoinedLaunches == 0 {
			continue
		}
		if maxSpinIdx < 0 || summary.Ranks[i].SpinNanos > summary.Ranks[maxSpinIdx].SpinNanos {
			maxSpinIdx = i
		}
		if minSpinIdx < 0 || summary.Ranks[i].SpinNanos < summary.Ranks[minSpinIdx].SpinNanos {
			minSpinIdx = i
		}
	}
	if maxSpinIdx >= 0 && summary.Ranks[maxSpinIdx].SpinNanos > 0 {
		summary.Ranks[maxSpinIdx].DominantSpinRank = true
	}

	primaryKernel := ""
	if len(kernels) > 0 {
		primaryKernel = kernels[0]
	}
	kernelDesc := strings.Join(kernels, ", ")
	if len(kernels) > 3 {
		kernelDesc = fmt.Sprintf("%s, and %d more", strings.Join(kernels[:3], ", "), len(kernels)-3)
	}

	joinDesc := fmt.Sprintf("%d by (rank, kernel, grid_id)", summary.GridIDMatches)
	if summary.FallbackMatches > 0 {
		if summary.GridIDMatches > 0 {
			joinDesc += fmt.Sprintf(", %d by kernel-order fallback", summary.FallbackMatches)
		} else {
			joinDesc = fmt.Sprintf("%d by kernel-order fallback", summary.FallbackMatches)
		}
	}

	finding := fmt.Sprintf(
		"Measured in-kernel IKET collective breakdown across %d launch(es) on %d/%d rank(s) (%s; joined %s): %.3f ms total spin vs %.3f ms transfer/active (%.1f%% spin; mean %.3f ms spin, %.3f ms transfer per rank).",
		summary.JoinedLaunches, summary.RanksWithIKET, len(ranks), kernelDesc, joinDesc,
		float64(summary.TotalSpinNanos)/1e6, float64(summary.TotalTransferNanos)/1e6, summary.SpinPct,
		float64(summary.MeanSpinNanos)/1e6, float64(summary.MeanTransferNanos)/1e6,
	)
	if maxSpinIdx >= 0 && minSpinIdx >= 0 && maxSpinIdx != minSpinIdx && summary.Ranks[maxSpinIdx].SpinNanos > 0 {
		hi := summary.Ranks[maxSpinIdx]
		lo := summary.Ranks[minSpinIdx]
		finding += fmt.Sprintf(
			" Most spin on %s (%.3f ms spin, %.1f%%) vs least spin on %s (%.3f ms spin, %.1f%%).",
			hi.Rank, float64(hi.SpinNanos)/1e6, hi.SpinPct,
			lo.Rank, float64(lo.SpinNanos)/1e6, lo.SpinPct,
		)
	}

	severity := SeverityCost
	rec := "IKET directly separates collective spin from active transfer. Because spin dominates, recover the time upstream on the lowest-spin (latest-arriving) rank before tuning collective transfer bandwidth."
	if summary.TotalSpinNanos == 0 {
		severity = SeverityContext
		rec = "IKET measured zero collective spin across joined launches; collective duration is active transfer/compute rather than peer-arrival waiting."
	} else if summary.SpinPct < 25 {
		rec = "IKET measured active transfer/compute dominating over spin; focus on collective transfer efficiency or compute overlap rather than arrival skew."
	}

	item := &Item{
		Rule:                     "iket-collective-spin",
		Severity:                 severity,
		Category:                 CategoryCommunication,
		EvidenceLevel:            EvidenceObserved,
		Location:                 Location{Kernel: primaryKernel},
		DeviceTimeNanos:          summary.TotalSpinNanos,
		magnitude:                fmt.Sprintf("%.3f ms measured spin vs %.3f ms transfer (%.1f%% spin)", float64(summary.TotalSpinNanos)/1e6, float64(summary.TotalTransferNanos)/1e6, summary.SpinPct),
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "compare pre-collective compute and host launch timing on the lowest-spin (latest-arriving) rank against the highest-spin rank",
	}
	return summary, item
}

func (s *IKETCollectiveSummary) writeMarkdown(sb *strings.Builder) {
	if s == nil || s.JoinedLaunches == 0 {
		return
	}
	fmt.Fprintf(sb, "### Measured IKET collective spin vs transfer\n\n%d joined launches across %d rank(s): %.3f ms spin vs %.3f ms transfer (%.1f%% spin).\n\n",
		s.JoinedLaunches, s.RanksWithIKET, float64(s.TotalSpinNanos)/1e6, float64(s.TotalTransferNanos)/1e6, s.SpinPct)
	sb.WriteString("| rank | joined | spin ms | transfer ms | spin % |\n|---|---:|---:|---:|---:|\n")
	for _, r := range s.Ranks {
		if r.JoinedLaunches == 0 {
			fmt.Fprintf(sb, "| %s | 0 | - | - | - |\n", r.Rank)
			continue
		}
		fmt.Fprintf(sb, "| %s | %d | %.3f | %.3f | %.1f%% |\n",
			r.Rank, r.JoinedLaunches, float64(r.SpinNanos)/1e6, float64(r.TransferNanos)/1e6, r.SpinPct)
	}
	sb.WriteString("\n")
}
