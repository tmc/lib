package cudaprof

import (
	"testing"
)

func TestAnalyze(t *testing.T) {
	nodes := []DependencyNode{{"start", "marker:0", "cupti", 0, 0}, {"left", "activity:0", "cupti", 0, 10}, {"right", "activity:1", "cupti", 0, 6}, {"wait", "event:0", "cupti", 10, 12}, {"deliver", "marker:1", "cupti", 12, 12}}
	edges := []DependencyEdge{{"start", "left", "stream_order", "stream:0"}, {"start", "right", "graph_edge", "graph:0"}, {"left", "wait", "event_wait", "event:0"}, {"right", "wait", "graph_edge", "graph:1"}, {"wait", "deliver", "host_materialization", "sync:0"}}
	for _, tt := range []struct {
		name    string
		graph   DependencyGraph
		state   string
		work    int64
		wantErr bool
	}{
		{"parallel event graph and materialization", DependencyGraph{nodes, edges, "start", "deliver", true, nil}, "complete", 12, false},
		{"missing records", DependencyGraph{nodes, edges, "start", "deliver", true, []string{"event activity disabled"}}, "partial", 0, false},
		{"unverified inventory", DependencyGraph{nodes, edges, "start", "deliver", false, nil}, "partial", 0, false},
		{"missing delivery", DependencyGraph{nodes, edges, "start", "missing", true, nil}, "partial", 0, false},
		{"timestamp proximity rejected", DependencyGraph{nodes, []DependencyEdge{{"left", "wait", "timestamp_adjacent", "activity:0"}}, "start", "deliver", true, nil}, "", 0, true},
		{"overlapping serial endpoints", DependencyGraph{nodes, []DependencyEdge{{"left", "right", "stream_order", "stream:0"}}, "left", "right", true, nil}, "", 0, true},
		{"no raw provenance", DependencyGraph{nodes, []DependencyEdge{{"start", "left", "stream_order", ""}}, "start", "left", true, nil}, "", 0, true},
		{"disconnected", DependencyGraph{nodes, nil, "start", "deliver", true, nil}, "partial", 0, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, e := AnalyzeDependency(tt.graph)
			if (e != nil) != tt.wantErr {
				t.Fatalf("error=%v", e)
			}
			if e == nil && (r.State != tt.state || r.WorkNS != tt.work) {
				t.Fatalf("report=%+v", r)
			}
		})
	}
}

func TestAnalyzeCycle(t *testing.T) {
	_, err := AnalyzeDependency(DependencyGraph{Nodes: []DependencyNode{{"a", "a", "clock", 0, 0}, {"b", "b", "clock", 0, 0}}, Edges: []DependencyEdge{{"a", "b", "graph_edge", "edge:0"}, {"b", "a", "graph_edge", "edge:1"}}})
	if err == nil {
		t.Fatal("accepted cycle")
	}
}
