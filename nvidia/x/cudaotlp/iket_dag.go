package cudaotlp

import (
	"cmp"
	"fmt"
	"slices"
)

// IKETEdge is a producer-consumer dependency between two IKET stages, such
// as a TMA load stage feeding an MMA stage through an mbarrier.
//
// Scope selects which ranges are paired: "warp" pairs ranges on the same
// warp, "block" pairs ranges in the same CTA across warps, and "grid" pairs
// ranges across the whole launch. An empty Scope means "warp", as in
// iket.DAG.CheckTraceScoped. Within a scope the n-th FromStage range, in
// start order, is paired with the n-th ToStage range.
type IKETEdge struct {
	FromStage string `json:"from_stage"`
	ToStage   string `json:"to_stage"`
	Scope     string `json:"scope,omitempty"`
}

func (e IKETEdge) validate() error {
	if e.FromStage == "" || e.ToStage == "" {
		return fmt.Errorf("cudaotlp: iket edge %q -> %q: empty stage", e.FromStage, e.ToStage)
	}
	switch e.Scope {
	case "", "warp", "block", "grid":
		return nil
	}
	return fmt.Errorf("cudaotlp: iket edge %q -> %q: unknown scope %q", e.FromStage, e.ToStage, e.Scope)
}

// linkIKETEdges adds a [SpanLink] from each consumer stage span to its
// producer stage span and records the handoff on the consumer.
// spans[i] must be the span built from launch.Ranges[i].
func linkIKETEdges(t *IKETTrace, launch IKETLaunch, names []string, spans []Span, edges []IKETEdge) {
	type scopeKey struct{ rank, x, y, z, warp int }
	key := func(scope string, loc IKETLocation) scopeKey {
		switch scope {
		case "grid":
			return scopeKey{rank: loc.Rank}
		case "block":
			return scopeKey{rank: loc.Rank, x: loc.Block, y: loc.BlockY, z: loc.BlockZ}
		}
		return scopeKey{rank: loc.Rank, x: loc.Block, y: loc.BlockY, z: loc.BlockZ, warp: loc.Warp}
	}
	byStart := func(a, b int) int {
		ra, rb := launch.Ranges[a], launch.Ranges[b]
		return cmp.Or(
			cmp.Compare(ra.StartTs, rb.StartTs),
			cmp.Compare(ra.EndTs, rb.EndTs),
			cmp.Compare(ra.LocationID, rb.LocationID),
			cmp.Compare(a, b),
		)
	}
	for _, e := range edges {
		from := make(map[scopeKey][]int)
		to := make(map[scopeKey][]int)
		for i, r := range launch.Ranges {
			switch names[i] {
			case e.FromStage:
				k := key(e.Scope, t.LocationTable[r.LocationID])
				from[k] = append(from[k], i)
			case e.ToStage:
				k := key(e.Scope, t.LocationTable[r.LocationID])
				to[k] = append(to[k], i)
			}
		}
		for k, cons := range to {
			prods := from[k]
			slices.SortFunc(prods, byStart)
			slices.SortFunc(cons, byStart)
			for n := range min(len(prods), len(cons)) {
				p, c := &spans[prods[n]], &spans[cons[n]]
				latency := int64(c.Start) - int64(p.End)
				c.Links = append(c.Links, SpanLink{
					TraceID: p.TraceID,
					SpanID:  p.SpanID,
					Attrs: map[string]any{
						"dag.producer_stage":     e.FromStage,
						"dag.handoff_latency_ns": latency,
					},
				})
				valid := p.Start <= c.End
				c.Attrs["dag.producer_stage"] = e.FromStage
				c.Attrs["dag.producer_span_id"] = p.SpanID
				c.Attrs["dag.producer_warp_id"] = t.LocationTable[launch.Ranges[prods[n]].LocationID].Warp
				c.Attrs["dag.handoff_latency_ns"] = latency
				c.Attrs["dag.ordering_valid"] = valid
				c.Attrs["dag.consumer_starved"] = valid && latency < 0
			}
		}
	}
}

// IKETDAGAttrs summarizes the producer-consumer links that [IKETOptions.Edges]
// added to IKET stage spans, for the parent kernel span. It returns nil when
// spans carry no such links.
//
// dag.starved_handoffs counts consumers that started before their producer
// ended, dag.violations counts consumers that ended before their producer
// started, and dag.critical_path_ns is the longest time from the start of a
// chain's first producer to the end of its last consumer, following each
// consumer's latest-ending producer.
func IKETDAGAttrs(spans []Span) map[string]any {
	byID := make(map[string]int, len(spans))
	for i, s := range spans {
		byID[s.SpanID] = i
	}
	// producer returns the index of the latest-ending linked producer of
	// spans[i], or -1.
	producer := func(i int) int {
		p := -1
		for _, l := range spans[i].Links {
			if _, ok := l.Attrs["dag.producer_stage"]; !ok {
				continue
			}
			j, ok := byID[l.SpanID]
			if ok && (p < 0 || spans[j].End > spans[p].End) {
				p = j
			}
		}
		return p
	}
	const (
		unvisited = iota
		visiting
		done
	)
	state := make([]int, len(spans))
	chainStart := make([]uint64, len(spans))
	var start func(i int) uint64
	start = func(i int) uint64 {
		switch state[i] {
		case done:
			return chainStart[i]
		case visiting: // cycle: treat as a chain root
			return spans[i].Start
		}
		state[i] = visiting
		s := spans[i].Start
		if p := producer(i); p >= 0 {
			s = min(s, start(p))
		}
		state[i], chainStart[i] = done, s
		return s
	}

	var handoffs, starved, violations int
	var critical int64
	for i, s := range spans {
		if _, ok := s.Attrs["dag.producer_span_id"]; !ok {
			continue
		}
		handoffs++
		if v, _ := s.Attrs["dag.consumer_starved"].(bool); v {
			starved++
		}
		if v, _ := s.Attrs["dag.ordering_valid"].(bool); !v {
			violations++
		}
		if s.End >= start(i) {
			critical = max(critical, int64(s.End-start(i)))
		}
	}
	if handoffs == 0 {
		return nil
	}
	return map[string]any{
		"dag.critical_path_ns": critical,
		"dag.starved_handoffs": starved,
		"dag.violations":       violations,
	}
}
