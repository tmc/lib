package advise

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
)

func TestAuditGraphReplay(t *testing.T) {
	const driverLaunch, runtimeLaunch, graphInstantiate = 514, 311, 502
	for _, tc := range []struct {
		name       string
		addCalls   func(*obsjournaltest.Builder)
		addRecords func(*obsjournaltest.Builder)
		badStatus  map[string]any
		want       string
	}{
		{
			name: "two nodes share one runtime launch",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("runtime", runtimeLaunch, 7, 1, 5, 1)
				b.Call("driver", driverLaunch, 7, 2, 4, 1)
			},
			want: "Matched 2 of 3 timed kernel records to retained CUDA Graph launches. The distinct host launch call count was 1.",
		},
		{
			name: "unresolved records reported separately",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("driver", driverLaunch, 7, 1, 5, 1)
			},
			addRecords: func(b *obsjournaltest.Builder) {
				b.GraphNode(0, 1, 40, 45, 3, 2)
			},
			want: "The count of additional graph-marked kernel records without a unique launch link was 1.",
		},
		{
			name: "duplicate launch correlation",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("runtime", runtimeLaunch, 7, 1, 5, 1)
				b.Call("runtime", runtimeLaunch, 7, 6, 8, 1)
			},
		},
		{
			name: "construction correlation",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("driver", graphInstantiate, 7, 1, 5, 1)
			},
		},
		{
			name: "invalid activity",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("runtime", runtimeLaunch, 7, 1, 5, 1)
			},
			addRecords: func(b *obsjournaltest.Builder) {
				b.GraphNode(0, 1, 0, 45, 1, 2)
			},
		},
		{
			name: "dropped records",
			addCalls: func(b *obsjournaltest.Builder) {
				b.Call("runtime", runtimeLaunch, 7, 1, 5, 1)
			},
			badStatus: map[string]any{"dropped_records": 1},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := obsjournaltest.New()
			tc.addCalls(b)
			b.GraphNode(0, 1, 10, 20, 1, 2)
			b.GraphNode(0, 1, 21, 30, 1, 2)
			b.Kernel(31, 36, 2)
			if tc.addRecords != nil {
				tc.addRecords(b)
			}
			status := obsjournaltest.CompleteStatus()
			for field, val := range tc.badStatus {
				status[field] = val
			}
			cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, status)
			var report Report
			auditRetainedTimeline(cap, &report)
			if tc.want == "" {
				if len(report.Items) != 0 {
					t.Fatalf("unexpected graph finding: %+v", report.Items)
				}
				return
			}
			if len(report.Items) != 1 {
				t.Fatalf("got %d findings, want one", len(report.Items))
			}
			item := report.Items[0]
			if item.Rule != "graph-replay-observed" || item.Severity != SeverityContext ||
				item.EvidenceLevel != EvidenceObserved || !item.NoRuntimeAttribution ||
				item.DeviceTimeNanos != 0 || item.HostTimeNanos != 0 ||
				!strings.Contains(item.Finding, tc.want) {
				t.Fatalf("unexpected graph finding: %+v", item)
			}
		})
	}
}

func TestAuditGraphReplayKeepsJournalsSeparate(t *testing.T) {
	a, b := obsjournaltest.New(), obsjournaltest.New()
	a.GraphNode(0, 1, 10, 20, 1, 2)
	b.Call("runtime", 311, 7, 1, 5, 1)
	cap := testCapture(map[string][]byte{"a.journal": a.Finalize(), "b.journal": b.Finalize()},
		obsjournaltest.CompleteStatus())
	var report Report
	auditRetainedTimeline(cap, &report)
	if len(report.Items) != 0 {
		t.Fatalf("matched a graph node to another journal: %+v", report.Items)
	}
}
