package cudaotlp

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// RankClock identifies a caller-verified mapping to a shared Unix nanosecond
// timeline. Domain names the shared host clock; Calibration identifies the
// retained per-device calibration receipt. UncertaintyNs includes the mapping
// from the host monotonic clock to Unix time. Zero uncertainty is unavailable.
// Ranks sharing one device and receipt share their clock offset, so their
// relative uncertainty is zero. A receipt cannot name different devices.
// This type does not measure or verify a calibration.
type RankClock struct {
	Rank, Device        int
	Domain, Calibration string
	UncertaintyNs       uint64
}

// CollectiveRank is an observed rank's arrival, data-ready and completion
// timestamps, already mapped using Clock. DataReady is not inferred from an
// NCCL kernel start or a host enqueue timestamp.
type CollectiveRank struct {
	Clock                          RankClock
	Arrival, DataReady, Completion uint64
}

// CollectiveTrace is one operation with explicit expected rank membership.
// Capture, Communicator and Sequence identify its provenance and operation.
// Missing ranks are retained as incomplete coverage; waits are not estimated.
type CollectiveTrace struct {
	Capture, Communicator, Operation string
	Sequence                         uint64
	Expected                         []int
	Ranks                            []CollectiveRank
}

// CollectiveSpans emits one span per observed rank on a shared trace. The
// last-arrival rank and wait are only resolved for complete membership and
// gaps at least as large as the compared clocks' relative uncertainty (their
// sum across distinct mappings, zero for a shared device and receipt).
// A last-arrival tie, absent calibration, or incomplete capture omits the
// derived numeric attributes. It does not claim time spent in data movement.
func CollectiveSpans(traceID, parentID string, rec CollectiveTrace) ([]Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return nil, fmt.Errorf("cudaotlp: collective trace: %w", err)
	}
	if parentID != "" {
		if _, err := decodeID(parentID, 8); err != nil {
			return nil, fmt.Errorf("cudaotlp: collective parent: %w", err)
		}
	}
	if rec.Capture == "" || rec.Communicator == "" || rec.Operation == "" || len(rec.Expected) == 0 || len(rec.Expected) > 4096 || len(rec.Ranks) > 4096 {
		return nil, fmt.Errorf("cudaotlp: invalid collective identity or membership")
	}
	expected := make(map[int]bool)
	for _, r := range rec.Expected {
		if r < 0 || expected[r] {
			return nil, fmt.Errorf("cudaotlp: invalid expected rank")
		}
		expected[r] = true
	}
	ranks := append([]CollectiveRank(nil), rec.Ranks...)
	sort.Slice(ranks, func(i, j int) bool { return ranks[i].Clock.Rank < ranks[j].Clock.Rank })
	domain := ""
	receipts := map[string]int{}
	for i, r := range ranks {
		c := r.Clock
		if !expected[c.Rank] || (i > 0 && ranks[i-1].Clock.Rank == c.Rank) {
			return nil, fmt.Errorf("cudaotlp: rank %d: invalid membership", c.Rank)
		}
		if err := checkRankClock(c, domain, receipts); err != nil {
			return nil, err
		}
		if r.Arrival == 0 || r.Arrival > r.DataReady || r.DataReady > r.Completion || r.Completion > math.MaxInt64 {
			return nil, fmt.Errorf("cudaotlp: rank %d: invalid phase timestamps", c.Rank)
		}
		domain = c.Domain
	}
	complete := len(ranks) == len(expected)
	last := -1
	for i, r := range ranks {
		if last < 0 || r.Arrival > ranks[last].Arrival {
			last = i
		}
	}
	lastResolved := complete && len(ranks) > 1
	if last >= 0 {
		for i, r := range ranks {
			if i == last {
				continue
			}
			u, known := relativeUncertainty(r.Clock, ranks[last].Clock)
			if !known || ranks[last].Arrival-r.Arrival < u || ranks[last].Arrival == r.Arrival {
				lastResolved = false
			}
		}
	}
	out := make([]Span, 0, len(ranks))
	for _, r := range ranks {
		c := r.Clock
		attrs := map[string]any{"span_kind": "collective", "capture_id": rec.Capture, "collective.communicator": rec.Communicator, "collective.operation": rec.Operation, "collective.sequence": strconv.FormatUint(rec.Sequence, 10), "rank": c.Rank, "device": c.Device, "clock.domain": c.Domain, "clock.calibration": c.Calibration, "clock.uncertainty_ns": c.UncertaintyNs, "collective.complete": complete, "collective.last_rank_unresolved": !lastResolved, "collective.wait_for_last_rank_unresolved": true}
		if lastResolved {
			l := ranks[last]
			u, _ := relativeUncertainty(c, l.Clock)
			attrs["collective.last_rank"] = l.Clock.Rank
			attrs["collective.wait_uncertainty_ns"] = u
			attrs["collective.wait_for_last_rank_unresolved"] = false
			attrs["collective.wait_for_last_rank_ns"] = l.Arrival - r.Arrival
		}
		id := DeterministicSpanID(traceID, "collective", rec.Capture, rec.Communicator, strconv.FormatUint(rec.Sequence, 10), strconv.Itoa(c.Rank))
		out = append(out, Span{TraceID: strings.ToLower(traceID), ParentID: strings.ToLower(parentID), SpanID: id, Name: rec.Operation, Start: r.Arrival, End: r.Completion, Attrs: attrs, Events: []Event{{Time: r.Arrival, Name: "collective.arrival"}, {Time: r.DataReady, Name: "collective.data_ready"}, {Time: r.Completion, Name: "collective.completion"}}})
	}
	return out, nil
}

// RankOperation is an ordered step operation measured on a rank's shared
// timeline. Every rank must provide the same operation names in the same order.
type RankOperation struct {
	Name       string
	Start, End uint64
}

// RankStep contains one rank's complete ordered operation observations.
// Clock has the same caller-verified provenance contract as CollectiveRank.
type RankStep struct {
	Clock      RankClock
	Operations []RankOperation
}

// RankStraggler describes a resolved slowest finishing rank and the operation
// where its completion lead over the next finishing rank grew most. Resolved
// false means the supplied clocks cannot distinguish the two finish times.
type RankStraggler struct {
	Rank, NextRank        int
	Operation             string
	Resolved              bool
	LeadNs, UncertaintyNs uint64
}

// AnalyzeRankStep compares a caller-declared complete set of step ranks. It
// refuses mismatched operation sequences and overlapping observations. It
// attributes growth only against the next finishing rank, not a causal cause.
func AnalyzeRankStep(ranks []RankStep) (RankStraggler, error) {
	out := RankStraggler{Rank: -1, NextRank: -1}
	if len(ranks) < 1 || len(ranks) > 4096 {
		return out, fmt.Errorf("cudaotlp: step requires 1..4096 ranks")
	}
	seen := map[int]bool{}
	receipts := map[string]int{}
	for _, r := range ranks {
		if err := checkRankClock(r.Clock, ranks[0].Clock.Domain, receipts); err != nil {
			return out, err
		}
		if seen[r.Clock.Rank] || len(r.Operations) == 0 || len(r.Operations) > 4096 || len(r.Operations) != len(ranks[0].Operations) {
			return out, fmt.Errorf("cudaotlp: rank %d: invalid membership or operation count", r.Clock.Rank)
		}
		seen[r.Clock.Rank] = true
		for j, op := range r.Operations {
			if op.Name == "" || op.Name != ranks[0].Operations[j].Name || op.Start == 0 || op.End < op.Start || op.End > math.MaxInt64/2 || (j > 0 && op.Start < r.Operations[j-1].End) {
				return out, fmt.Errorf("cudaotlp: rank %d: invalid operation timestamps or name at index %d", r.Clock.Rank, j)
			}
		}
	}
	if len(ranks) == 1 {
		return out, nil
	}
	order := make([]int, len(ranks))
	for i := range order {
		order[i] = i
	}
	end := func(i int) uint64 { ops := ranks[i].Operations; return ops[len(ops)-1].End }
	sort.Slice(order, func(i, j int) bool {
		if end(order[i]) == end(order[j]) {
			return ranks[order[i]].Clock.Rank < ranks[order[j]].Clock.Rank
		}
		return end(order[i]) > end(order[j])
	})
	a, b := ranks[order[0]], ranks[order[1]]
	var known bool
	out.UncertaintyNs, known = relativeUncertainty(a.Clock, b.Clock)
	out.LeadNs = end(order[0]) - end(order[1])
	if !known || out.LeadNs == 0 || out.LeadNs < out.UncertaintyNs {
		out.LeadNs = 0
		return out, nil
	}
	for _, peer := range ranks {
		if peer.Clock.Rank == a.Clock.Rank {
			continue
		}
		gap := end(order[0]) - peer.Operations[len(peer.Operations)-1].End
		u, known := relativeUncertainty(a.Clock, peer.Clock)
		if !known || gap < u {
			out.LeadNs = 0
			return out, nil
		}
	}
	out.Rank, out.NextRank, out.Resolved = a.Clock.Rank, b.Clock.Rank, true
	// Difference of leads stays in int64 because timestamps are bounded above.
	var previous int64
	var largest int64
	for j, op := range a.Operations {
		lead := int64(op.End) - int64(b.Operations[j].End)
		if j == 0 {
			previous = int64(op.Start) - int64(b.Operations[j].Start)
		}
		growth := lead - previous
		// Two completion differences each carry the pair uncertainty.
		if growth > largest && uint64(growth) >= 2*out.UncertaintyNs {
			largest = growth
			out.Operation = op.Name
		}
		previous = lead
	}
	return out, nil
}

// RankStepSpans exports one rank-step span and its ordered operation children.
// Ranks must contain the caller-declared complete membership. The analysis is
// attached to rank-step spans; child times retain their calibration provenance.
func RankStepSpans(traceID, parentID, capture string, step uint64, ranks []RankStep) ([]Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return nil, fmt.Errorf("cudaotlp: rank step trace: %w", err)
	}
	if parentID != "" {
		if _, err := decodeID(parentID, 8); err != nil {
			return nil, fmt.Errorf("cudaotlp: rank step parent: %w", err)
		}
	}
	if capture == "" {
		return nil, fmt.Errorf("cudaotlp: rank step capture required")
	}
	result, err := AnalyzeRankStep(ranks)
	if err != nil {
		return nil, err
	}
	var out []Span
	ordered := append([]RankStep(nil), ranks...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].Clock.Rank < ordered[j].Clock.Rank })
	for _, r := range ordered {
		id := DeterministicSpanID(traceID, "rank_step", capture, strconv.FormatUint(step, 10), strconv.Itoa(r.Clock.Rank))
		attrs := map[string]any{"span_kind": "rank_step", "capture_id": capture, "step.index": strconv.FormatUint(step, 10), "rank": r.Clock.Rank, "device": r.Clock.Device, "clock.domain": r.Clock.Domain, "clock.calibration": r.Clock.Calibration, "clock.uncertainty_ns": r.Clock.UncertaintyNs, "rank.straggler_unresolved": !result.Resolved}
		if result.Resolved {
			attrs["rank.straggler"] = result.Rank
			attrs["rank.next"] = result.NextRank
			attrs["rank.lead_ns"] = result.LeadNs
			if result.Operation != "" {
				attrs["rank.lead_growth_operation"] = result.Operation
			}
		}
		out = append(out, Span{TraceID: strings.ToLower(traceID), ParentID: strings.ToLower(parentID), SpanID: id, Name: "rank step", Start: r.Operations[0].Start, End: r.Operations[len(r.Operations)-1].End, Attrs: attrs})
		for i, op := range r.Operations {
			child := map[string]any{"span_kind": "rank_operation", "rank": r.Clock.Rank, "device": r.Clock.Device, "clock.domain": r.Clock.Domain, "clock.calibration": r.Clock.Calibration, "clock.uncertainty_ns": r.Clock.UncertaintyNs}
			out = append(out, Span{TraceID: strings.ToLower(traceID), ParentID: id, SpanID: DeterministicSpanID(id, strconv.Itoa(i)), Name: op.Name, Start: op.Start, End: op.End, Attrs: child})
		}
	}
	return out, nil
}

func checkRankClock(c RankClock, domain string, receipts map[string]int) error {
	field := ""
	switch {
	case c.Rank < 0:
		field = "rank"
	case c.Device < 0:
		field = "device"
	case c.Domain == "" || (domain != "" && domain != c.Domain):
		field = "clock domain"
	case c.Calibration == "":
		field = "calibration receipt"
	case c.UncertaintyNs > math.MaxInt64/2:
		field = "uncertainty"
	}
	if field != "" {
		return fmt.Errorf("cudaotlp: rank %d: invalid %s", c.Rank, field)
	}
	if device, ok := receipts[c.Calibration]; ok && device != c.Device {
		return fmt.Errorf("cudaotlp: rank %d: calibration receipt shared across devices", c.Rank)
	}
	receipts[c.Calibration] = c.Device
	return nil
}

func relativeUncertainty(a, b RankClock) (uint64, bool) {
	if a.Device == b.Device && a.Calibration == b.Calibration {
		return 0, true
	}
	return a.UncertaintyNs + b.UncertaintyNs, a.UncertaintyNs > 0 && b.UncertaintyNs > 0
}
