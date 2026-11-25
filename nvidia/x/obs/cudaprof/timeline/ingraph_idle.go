package timeline

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
)

// InGraphIdleBucket summarizes gaps between executed kernel nodes in replays.
type InGraphIdleBucket struct {
	Journal      string  `json:"journal,omitempty"`
	Device       uint32  `json:"device"`
	GraphID      uint32  `json:"graph_id"`
	BatchBucket  string  `json:"batch_bucket"`
	Replays      int     `json:"replays"`
	SpanMeanNS   int64   `json:"span_mean_ns"`
	ActiveMeanNS int64   `json:"active_mean_ns"`
	IdleMeanNS   int64   `json:"idle_mean_ns"`
	IdlePct      float64 `json:"idle_pct"`
	GapCountMean float64 `json:"gap_count_mean"`
	GapMedianNS  int64   `json:"gap_median_ns"`
	GapP95NS     int64   `json:"gap_p95_ns"`
}

// InGraphIdleSummary reports observed interior gaps in node-level replays.
type InGraphIdleSummary struct {
	Status      string              `json:"status"`
	Reason      string              `json:"reason,omitempty"`
	StepIdleMS  float64             `json:"step_idle_ms,omitempty"`
	StepIdlePct float64             `json:"step_idle_pct,omitempty"`
	Buckets     []InGraphIdleBucket `json:"buckets,omitempty"`
}

// AnalyzeInGraphIdle measures gaps in the span from the first to the last
// kernel node of each recorded replay. bucket may label a replay from a node.
func AnalyzeInGraphIdle(mode string, acts []Activity, bucket func(Activity) string) InGraphIdleSummary {
	switch mode {
	case "graph":
		return InGraphIdleSummary{Status: "unavailable", Reason: "unavailable (graph-level capture; use --graph-trace=node)"}
	case "node":
	default:
		return InGraphIdleSummary{Status: "unavailable", Reason: "unavailable (node-level capture mode unconfirmed)"}
	}

	type replayKey struct {
		journal string
		device  uint32
		context uint32
		graph   uint32
		corr    uint32
	}
	replays := make(map[replayKey][]Activity)
	for _, a := range acts {
		if a.GraphID == 0 || a.Correlation == 0 || a.End <= a.Start ||
			(a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel")) {
			continue
		}
		k := replayKey{a.Journal, a.Device, a.Context, a.GraphID, a.Correlation}
		replays[k] = append(replays[k], a)
	}
	if len(replays) == 0 {
		return InGraphIdleSummary{Status: "unavailable", Reason: "unavailable (no identifiable graph node replays)"}
	}

	type bucketKey struct {
		journal string
		device  uint32
		graph   uint32
		name    string
	}
	type totals struct {
		replays    int
		span, idle int64
		gaps       []int64
	}
	buckets := make(map[bucketKey]*totals)
	var span, idle int64
	for k, nodes := range replays {
		slices.SortFunc(nodes, func(a, b Activity) int {
			return cmp.Compare(a.Start, b.Start)
		})
		name := ""
		if bucket != nil {
			name = bucket(nodes[0])
		}
		if name == "" {
			name = fmt.Sprintf("graph:%d", k.graph)
		}
		bk := bucketKey{k.journal, k.device, k.graph, name}
		b := buckets[bk]
		if b == nil {
			b = new(totals)
			buckets[bk] = b
		}
		b.replays++
		first, end := nodes[0].Start, nodes[0].End
		var replayIdle int64
		for _, node := range nodes[1:] {
			if node.Start > end {
				gap := node.Start - end
				b.gaps = append(b.gaps, gap)
				replayIdle += gap
			}
			end = max(end, node.End)
		}
		b.span += end - first
		b.idle += replayIdle
		span += end - first
		idle += replayIdle
	}
	out := InGraphIdleSummary{
		Status:      "measured",
		StepIdleMS:  float64(idle) / float64(len(replays)) / 1e6,
		StepIdlePct: 100 * float64(idle) / float64(span),
	}
	for k, b := range buckets {
		row := InGraphIdleBucket{
			Journal: k.journal, Device: k.device, GraphID: k.graph, BatchBucket: k.name, Replays: b.replays,
			SpanMeanNS:   b.span / int64(b.replays),
			ActiveMeanNS: (b.span - b.idle) / int64(b.replays),
			IdleMeanNS:   b.idle / int64(b.replays),
			IdlePct:      100 * float64(b.idle) / float64(b.span),
			GapCountMean: float64(len(b.gaps)) / float64(b.replays),
		}
		if n := len(b.gaps); n != 0 {
			slices.Sort(b.gaps)
			row.GapMedianNS = b.gaps[(n-1)/2]
			row.GapP95NS = b.gaps[n-1-n/20]
		}
		out.Buckets = append(out.Buckets, row)
	}
	slices.SortFunc(out.Buckets, func(a, b InGraphIdleBucket) int {
		return cmp.Or(cmp.Compare(a.Journal, b.Journal), cmp.Compare(a.Device, b.Device), cmp.Compare(a.GraphID, b.GraphID), cmp.Compare(a.BatchBucket, b.BatchBucket))
	})
	return out
}

// InGraphIdle measures the node-level replays in a decoded capture.
func (r *Records) InGraphIdle() InGraphIdleSummary {
	if len(r.Graphs) != 0 {
		return AnalyzeInGraphIdle("graph", nil, nil)
	}
	modeByJournal := make(map[string]string)
	for _, j := range r.Journals {
		modeByJournal[j.Name] = j.GraphTraceMode
	}
	if r.CheckTimed() != nil {
		return InGraphIdleSummary{Status: "unavailable", Reason: "unavailable (untimed kernel records)"}
	}
	for _, a := range r.Activities {
		if a.GraphID != 0 && modeByJournal[a.Journal] != "node" {
			return AnalyzeInGraphIdle(modeByJournal[a.Journal], nil, nil)
		}
	}
	rangesByJournal := make(map[string][]Range)
	for _, r := range r.Ranges {
		name := r.Name
		if i := strings.LastIndexByte(name, '/'); i >= 0 {
			name = name[i+1:]
		}
		var count uint64
		if _, err := fmt.Sscanf(name, "B=%d", &count); err != nil || count == 0 || name != fmt.Sprintf("B=%d", count) {
			continue
		}
		r.Name = name
		rangesByJournal[r.Journal] = append(rangesByJournal[r.Journal], r)
	}
	return AnalyzeInGraphIdle("node", r.Activities, func(a Activity) string {
		var label string
		for _, r := range rangesByJournal[a.Journal] {
			if r.Start <= a.Start && a.Start < r.End {
				if label != "" && label != r.Name {
					return ""
				}
				label = r.Name
			}
		}
		return label
	})
}
