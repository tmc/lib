package main

import (
	"encoding/binary"
	"io"
	"os"
	"reflect"
	"testing"
	"time"
)

// TestCaptureGraphArgsEndToEnd reads the agent's graph-args scenario: three
// kernel nodes instantiated at correlation 10 and replayed eight times,
// with host updates of single nodes, a whole-graph update and updates the
// agent cannot read between the replays, and graphs whose nodes the device
// may update or launch. Each replayed kernel must carry the arguments of
// its node's latest snapshot before its replay, never one taken after it,
// or none and the reason. The oracle is the scenario's own schedule, in
// cupti_agent_control.c, not the agent's records.
func TestCaptureGraphArgsEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{target, "graph-args"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Args:         true,
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	j := result.Args
	if j == nil || j.Graph == nil {
		t.Fatalf("capture reports no graph args join (capture error %q)", result.CaptureError)
	}

	// want gives, for each replay correlation, each node's M, or the reason
	// it has none.
	type node struct {
		m      int32
		reason string
		grid   uint32
	}
	update := node{reason: "exec_update"}
	want := map[uint32]map[uint64]node{
		11: {1: {100, "", 1}, 2: {200, "", 2}, 3: {300, "", 3}},
		12: {1: {100, "", 1}, 2: {200, "", 2}, 3: {300, "", 3}},
		14: {1: {111, "", 7}, 2: {200, "", 2}, 3: {300, "", 3}},
		17: {1: {111, "", 7}, 2: {222, "", 2}, 3: {300, "", 3}},
		19: {1: {111, "", 7}, 2: {222, "", 2}, 3: {333, "", 3}},
		21: {1: update, 2: update, 3: update},
		23: {1: {444, "", 4}, 2: update, 3: update},
		26: {1: {444, "", 4}, 2: {reason: "runtime_node_params"}, 3: update},
		31: {4: {reason: "device_updatable"}, 6: {reason: "node_params_error"}, 77: {reason: "no_snapshot"}},
		42: {5: {reason: "device_launch"}},
	}
	seen := 0
	for _, a := range result.Activities {
		if a.Subtype != "kernel" || a.GraphNodeID == 0 {
			continue
		}
		seen++
		w, ok := want[a.Correlation][a.GraphNodeID-0x8100]
		if !ok {
			t.Errorf("kernel of node %#x at replay %d is not in the schedule", a.GraphNodeID, a.Correlation)
			continue
		}
		if w.reason != "" {
			if a.Args != nil {
				t.Errorf("replay %d node %d: args from snapshot %+v, want none (%s)", a.Correlation, a.GraphNodeID-0x8100, a.Args.Graph, w.reason)
			}
			continue
		}
		if a.Args == nil || a.Args.Graph == nil {
			t.Errorf("replay %d node %d: no args, want M = %d", a.Correlation, a.GraphNodeID-0x8100, w.m)
			continue
		}
		g := a.Args.Graph
		if g.NodeID != a.GraphNodeID || g.Correlation >= a.Correlation {
			t.Errorf("replay %d node %#x: snapshot of node %#x at %d", a.Correlation, a.GraphNodeID, g.NodeID, g.Correlation)
		}
		if g.Grid != [3]uint32{w.grid, 1, 1} {
			t.Errorf("replay %d node %d: grid %v, want [%d 1 1]", a.Correlation, a.GraphNodeID-0x8100, g.Grid, w.grid)
		}
		b, err := a.Args.Param(0)
		if err != nil {
			t.Errorf("replay %d node %d: %v", a.Correlation, a.GraphNodeID-0x8100, err)
			continue
		}
		if m := int32(binary.LittleEndian.Uint32(b)); m != w.m {
			t.Errorf("replay %d node %d: M = %d, want %d", a.Correlation, a.GraphNodeID-0x8100, m, w.m)
		}
	}
	if seen != 28 {
		t.Errorf("got %d graph kernel records, want 28", seen)
	}

	g := j.Graph
	wantWithout := map[string]uint64{"exec_update": 6, "runtime_node_params": 1, "device_updatable": 1, "node_params_error": 1, "no_snapshot": 1, "device_launch": 1}
	if g.Kernels != 28 || g.WithArgs != 17 || !reflect.DeepEqual(g.WithoutArgs, wantWithout) {
		t.Errorf("graph join %+v, want 17 of 28 with args and %v without", g, wantWithout)
	}
	if g.Snapshots != 14 || g.Updates != 5 || g.ExecUpdates != 1 || g.Unmapped != 2 || g.Lost != 0 {
		t.Errorf("graph join counts %+v, want 14 snapshots, 5 updates, 1 whole-graph, 2 unmapped, none lost", g)
	}
	// The graph kernels are kernels: the top-level join partitions them too.
	if j.Kernels != 28 || j.WithArgs != 17 || j.Incomplete != 0 || j.Unjoined != 0 {
		t.Errorf("join %+v, want 17 of 28 kernels with args", j)
	}
	if p := j.Producer; p == nil || p.Graph == nil || p.Graph.Snapshots != g.Snapshots || p.Graph.TableFull != 0 {
		t.Errorf("producer graph account %+v, want %d snapshots and no table_full", p, g.Snapshots)
	}
}

// TestGraphArgsLostSnapshot drops one snapshot from an otherwise complete
// set: the missing one could have updated any node, so no replayed kernel
// may take arguments, and every one says why.
func TestGraphArgsLostSnapshot(t *testing.T) {
	var sets argSets
	for _, rec := range []string{
		`{"kind":"graph_args","snapshot":1,"event":"instantiate","correlation":10,"exec_id":1,"node_id":5,"template_node_id":6,"path":"params","size":4,"full_size":4,"params":[{"index":0,"offset":0,"size":4}],"part":0,"offset":0,"hex":"64000000","last":true}`,
		`{"kind":"graph_args","snapshot":3,"event":"instantiate","correlation":10,"exec_id":1,"node_id":7,"template_node_id":8,"path":"params","size":4,"full_size":4,"params":[{"index":0,"offset":0,"size":4}],"part":0,"offset":0,"hex":"c8000000","last":true}`,
	} {
		if err := sets.add([]byte(rec)); err != nil {
			t.Fatal(err)
		}
	}
	acts := []captureActivity{
		{Subtype: "kernel", Correlation: 11, GraphNodeID: 5},
		{Subtype: "kernel", Correlation: 11, GraphNodeID: 7},
	}
	j := joinKernelArgs(sets, acts, nil)
	if j.Graph == nil || j.Graph.WithArgs != 0 || j.Graph.WithoutArgs["snapshot_lost"] != 2 || j.Graph.Lost != 1 {
		t.Errorf("graph join %+v, want both kernels snapshot_lost and 1 lost", j.Graph)
	}
	for _, a := range acts {
		if a.Args != nil {
			t.Errorf("node %d took args despite a lost snapshot", a.GraphNodeID)
		}
	}
}
