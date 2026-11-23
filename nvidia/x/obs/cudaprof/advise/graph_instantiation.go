package advise

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func auditRetainedTimeline(cap *obsprofcore.Capture, report *Report) {
	journals, err := timeline.Journals(cap)
	if err != nil {
		return
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return
	}
	auditGraphInstantiations(report, records.GraphLifecycle)
	auditGraphReplay(cap, report, records)
	auditStreamSerialization(report, records)
	auditDeviceCopies(cap, report, records)
}

func auditGraphInstantiations(report *Report, events []timeline.GraphEvent) {
	type repeat struct {
		graph timeline.GraphIdentity
		count int
	}
	var patterns []*repeat
	lookup := make(map[timeline.GraphIdentity]*repeat)
	for _, l := range timeline.GraphLifecycle(events) {
		if l.Status != "matched" || events[l.Event].Kind != "instantiate" {
			continue
		}
		r := lookup[l.Source]
		if r == nil {
			r = &repeat{graph: l.Source}
			lookup[l.Source] = r
			patterns = append(patterns, r)
		}
		r.count++
	}
	for _, r := range patterns {
		if r.count < 2 {
			continue
		}
		report.Items = append(report.Items, Item{
			Rule: "repeated-graph-instantiation", Severity: SeverityContext, Category: CategoryDispatch, EvidenceLevel: EvidenceObserved,
			NoRuntimeAttribution:     true,
			Finding:                  fmt.Sprintf("%d successful instantiations reused graph handle %#x generation %d version %d in %s.", r.count, r.graph.Handle, r.graph.Generation, r.graph.Version, r.graph.Journal),
			ActionableRecommendation: "Check whether the repeated instantiations occur during initialization or recurring work. If execution parameters and lifetimes allow, keep a reusable executable for recurring work.",
			NextMeasurement:          "Measure graph API time in the steady window and compare executable reuse.",
		})
	}
}

// auditStreamSerialization counts explicit ordering evidence. An edge can be
// required for correctness and does not by itself show lost concurrency.
func auditStreamSerialization(report *Report, records timeline.Records) {
	if len(records.Dependencies) == 0 {
		return
	}
	graph := cudaprof.Observe(records)
	activity := func(id string) (timeline.Activity, bool) {
		index, ok := strings.CutPrefix(id, "activity:")
		if !ok {
			return timeline.Activity{}, false
		}
		i, err := strconv.Atoi(index)
		if err != nil || i < 0 || i >= len(records.Activities) {
			return timeline.Activity{}, false
		}
		a := records.Activities[i]
		return a, a.Subtype == "kernel"
	}
	contextSync := make(map[string]bool)
	for _, e := range records.Dependencies {
		if e.Site == "exit" && e.Kind == "context_sync" && e.Success != nil && *e.Success {
			contextSync[fmt.Sprintf("sync:%s:%d", e.Journal, e.Ordinal)] = true
		}
	}
	streams := make(map[string]map[uint32]bool)
	waitEdges := 0
	for _, e := range graph.Edges {
		from, ok := activity(e.From)
		if !ok {
			continue
		}
		switch e.Kind {
		case "event_wait":
			to, ok := activity(e.To)
			if ok && from.Journal == to.Journal && from.Context != 0 && from.Context == to.Context && from.Stream != to.Stream {
				waitEdges++
			}
		case "host_materialization":
			if contextSync[e.To] {
				if streams[e.To] == nil {
					streams[e.To] = make(map[uint32]bool)
				}
				streams[e.To][from.Stream] = true
			}
		}
	}
	multiStreamSyncs := 0
	for _, set := range streams {
		if len(set) > 1 {
			multiStreamSyncs++
		}
	}
	if waitEdges == 0 && multiStreamSyncs == 0 {
		return
	}
	report.Items = append(report.Items, Item{
		Rule: "stream-serialization", Severity: SeverityContext, Category: CategoryDispatch, EvidenceLevel: EvidenceObserved, NoRuntimeAttribution: true,
		Finding:                  fmt.Sprintf("Recorded dependencies contain %d cross-stream kernel ordering edges from event waits and %d context synchronizations with kernel predecessors on multiple streams.", waitEdges, multiStreamSyncs),
		ActionableRecommendation: "Review these ordering boundaries when investigating low overlap. Check which dependencies are required by the workload.",
		NextMeasurement:          "Compare matched timelines after changing a verified redundant boundary.",
	})
}
