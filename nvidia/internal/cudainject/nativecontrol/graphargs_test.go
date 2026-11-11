package nativecontrol_test

import (
	"encoding/binary"
	"encoding/hex"
	"reflect"
	"testing"
)

// graphArgsRecord is one graph node snapshot record. Its first part has
// the head; every part carries the snapshot number and its byte offset.
type graphArgsRecord struct {
	argsRecord
	Snapshot        uint64    `json:"snapshot"`
	Event           string    `json:"event"`
	ExecID          uint32    `json:"exec_id"`
	NodeID          uint64    `json:"node_id"`
	TemplateNodeID  uint64    `json:"template_node_id"`
	ToolsID         *uint64   `json:"tools_id"`
	Function        uint64    `json:"function"`
	ModuleID        uint32    `json:"module_id"`
	Grid            [3]uint32 `json:"grid"`
	Block           [3]uint32 `json:"block"`
	SharedMemory    uint32    `json:"shared_memory"`
	DeviceUpdatable bool      `json:"device_updatable"`
	DeviceLaunch    bool      `json:"device_launch"`
}

// graphArgsTotals is the finalized args record's graph object.
type graphArgsTotals struct {
	Instantiates      uint64            `json:"instantiates"`
	KernelNodes       uint64            `json:"kernel_nodes"`
	Snapshots         uint64            `json:"snapshots"`
	Recorded          uint64            `json:"recorded"`
	Updates           uint64            `json:"updates"`
	Unmapped          uint64            `json:"unmapped"`
	ExecUpdates       uint64            `json:"exec_updates"`
	Table             uint64            `json:"table"`
	TableHighWater    uint64            `json:"table_high_water"`
	TableFull         uint64            `json:"table_full"`
	DeviceUpdatable   uint64            `json:"device_updatable"`
	DeviceLaunch      uint64            `json:"device_launch"`
	ParamsError       uint64            `json:"params_error"`
	RuntimeUnread     uint64            `json:"runtime_unread"`
	CaptureBound      uint64            `json:"capture_bound"`
	QueueFull         uint64            `json:"queue_full"`
	QueueFullUnlisted uint64            `json:"queue_full_unlisted"`
	Absent            map[string]uint64 `json:"absent"`
}

// idleGraphs is the graph account of a capture that instantiated no graph.
func idleGraphs() *graphArgsTotals {
	return &graphArgsTotals{Table: 8192, Absent: map[string]uint64{
		"no_param_info": 0, "unresolved": 0, "param_info_error": 0, "null_param": 0,
		"launch_bound": 0, "param_limit": 0, "no_args": 0, "extra_malformed": 0, "unclassified": 0,
	}}
}

// snapshot is one graph node snapshot's parts put back together.
type snapshot struct {
	head  graphArgsRecord
	image []byte
}

// assembleSnapshots joins each snapshot's parts in snapshot order, failing
// on a part out of order, a gap, a missing last part or a short image.
func assembleSnapshots(t *testing.T, records []graphArgsRecord) []*snapshot {
	t.Helper()
	var out []*snapshot
	by := map[uint64]*snapshot{}
	open := map[uint64]bool{}
	parts := map[uint64]uint32{}
	for _, r := range records {
		s := by[r.Snapshot]
		if r.Part == 0 {
			if s != nil {
				t.Fatalf("snapshot %d has two first parts", r.Snapshot)
			}
			s = &snapshot{head: r}
			by[r.Snapshot] = s
			out = append(out, s)
		} else if s == nil || !open[r.Snapshot] || parts[r.Snapshot] != r.Part {
			t.Fatalf("snapshot %d: part %d out of order", r.Snapshot, r.Part)
		}
		if r.Offset != uint64(len(s.image)) {
			t.Fatalf("snapshot %d part %d starts at %d, image holds %d", r.Snapshot, r.Part, r.Offset, len(s.image))
		}
		b, err := hex.DecodeString(r.Hex)
		if err != nil {
			t.Fatalf("snapshot %d part %d: %v", r.Snapshot, r.Part, err)
		}
		s.image = append(s.image, b...)
		parts[r.Snapshot]++
		open[r.Snapshot] = !r.Last
	}
	for n, s := range by {
		if open[n] {
			t.Errorf("snapshot %d has no last part", n)
		}
		if uint64(len(s.image)) != s.head.Size {
			t.Errorf("snapshot %d: image of %d bytes, record says %d", n, len(s.image), s.head.Size)
		}
	}
	return out
}

// wantSnapshot is what the graph-args scenario's comment says each call
// sets. m is the first argument, -1 for a snapshot without bytes.
type wantSnapshot struct {
	event       string
	correlation uint32
	domain      string
	cbid        uint32
	exec        uint32
	node, tmpl  uint64
	function    uint64
	grid        uint32
	m           int32
	absent      string
	updatable   bool
	launch      bool
}

const (
	graphFunction = 0x4100
	graphKernel   = 0x2700
)

func node(n uint64) uint64 { return 0x8100 + n }
func tmpl(n uint64) uint64 { return 0x7100 + n }

var graphArgsWant = []wantSnapshot{
	{"instantiate", 10, "driver", 643, 0xe1, node(1), tmpl(1), graphFunction, 1, 100, "", false, false},
	{"instantiate", 10, "driver", 643, 0xe1, node(2), tmpl(2), graphFunction, 2, 200, "", false, false},
	{"instantiate", 10, "driver", 643, 0xe1, node(3), tmpl(3), graphKernel, 3, 300, "", false, false},
	{"set_params", 13, "driver", 538, 0xe1, node(1), tmpl(1), graphFunction, 7, 111, "", false, false},
	{"set_params", 15, "driver", 692, 0xe1, node(2), tmpl(2), graphFunction, 2, 222, "", false, false},
	{"set_params", 18, "runtime", 326, 0xe1, node(3), tmpl(3), graphKernel, 3, 333, "", false, false},
	{"exec_update", 20, "driver", 561, 0xe1, 0, 0, 0, 0, -1, "exec_update", false, false},
	{"node_set_params", 22, "driver", 714, 0xe1, node(1), tmpl(1), graphFunction, 4, 444, "", false, false},
	{"set_params", 24, "driver", 538, 0xe1, 0, tmpl(77), 0, 0, -1, "unmapped", false, false},
	{"node_set_params", 25, "runtime", 447, 0xe1, node(2), tmpl(2), 0, 0, -1, "runtime_node_params", false, false},
	{"instantiate", 30, "driver", 656, 0xe2, node(4), tmpl(4), graphFunction, 4, 400, "", true, false},
	{"instantiate", 30, "driver", 656, 0xe2, node(6), tmpl(6), 0, 0, -1, "node_params_error", false, false},
	{"instantiate", 40, "runtime", 418, 0xe3, node(5), tmpl(5), graphFunction, 5, 500, "", false, true},
	{"set_params", 45, "driver", 538, 0xe3, 0, tmpl(5), 0, 0, -1, "unmapped", false, false},
}

// TestGraphArgs instantiates graphs of kernel nodes, updates them between
// replays in every way the host can, and checks each snapshot the agent
// records: which node, which call and correlation it stands for, and the
// parameters it holds, decoded by the function's layout. Updates the agent
// cannot see into, of the whole graph or by an unread runtime struct, of a
// node it does not hold or whose parameters the driver would not return,
// must be recorded without bytes and their reason; device-updatable nodes
// and device-launch graphs must say so. The finalized counts must match.
// Module capture, which follows some of the same calls, must change none of
// it.
func TestGraphArgs(t *testing.T) {
	for _, modules := range []string{"0", "1"} {
		t.Run("modules="+modules, func(t *testing.T) { testGraphArgs(t, modules) })
	}
}

func testGraphArgs(t *testing.T, modules string) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_MODULES=" + modules}, "graph-args")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Clones != 7 || result.Kernels != 28 {
		t.Fatalf("stub delivered %d clones and %d kernels, want 7 and 28", result.Clones, result.Kernels)
	}
	// One read for each kernel node instantiated; never for an update.
	if result.NodeParamsCalls != 6 {
		t.Errorf("node params calls = %d, want 6", result.NodeParamsCalls)
	}
	c := only(t, captures)
	if got := capabilityString(t, c, "graph_arg_capture"); got != "collected" {
		t.Errorf("capability graph_arg_capture = %q, want collected", got)
	}
	if got := capabilityNumber(t, c, "graph_nodes"); got != 8192 {
		t.Errorf("capability graph_nodes = %v, want 8192", got)
	}
	snaps := assembleSnapshots(t, c.graphArgs)
	if len(snaps) != len(graphArgsWant) {
		t.Fatalf("got %d snapshots, want %d", len(snaps), len(graphArgsWant))
	}
	for i, w := range graphArgsWant {
		s := snaps[i]
		h := s.head
		if h.Snapshot != uint64(i+1) {
			t.Errorf("snapshot %d numbered %d", i+1, h.Snapshot)
		}
		if h.Event != w.event || h.Correlation != w.correlation || h.Domain != w.domain || h.CBID != w.cbid {
			t.Errorf("snapshot %d: %s at %d by %s %d, want %s at %d by %s %d", i+1, h.Event, h.Correlation, h.Domain, h.CBID, w.event, w.correlation, w.domain, w.cbid)
		}
		if h.ExecID != w.exec || h.NodeID != w.node || h.TemplateNodeID != w.tmpl {
			t.Errorf("snapshot %d: exec %#x node %#x template %#x, want %#x %#x %#x", i+1, h.ExecID, h.NodeID, h.TemplateNodeID, w.exec, w.node, w.tmpl)
		}
		if h.Absent != w.absent || h.DeviceUpdatable != w.updatable || h.DeviceLaunch != w.launch {
			t.Errorf("snapshot %d: absent %q updatable %v launch %v, want %q %v %v", i+1, h.Absent, h.DeviceUpdatable, h.DeviceLaunch, w.absent, w.updatable, w.launch)
		}
		if h.ToolsID != nil {
			t.Errorf("snapshot %d: tools_id %d from a driver without cuGraphNodeGetToolsId", i+1, *h.ToolsID)
		}
		if w.m < 0 {
			if h.Size != 0 || h.Params != nil {
				t.Errorf("snapshot %d: %d bytes and a layout, want none", i+1, h.Size)
			}
			continue
		}
		if h.Function != w.function || h.Grid != [3]uint32{w.grid, 1, 1} {
			t.Errorf("snapshot %d: function %#x grid %v, want %#x [%d 1 1]", i+1, h.Function, h.Grid, w.function, w.grid)
		}
		l := &launchArgs{head: h.argsRecord, image: s.image}
		if m := int32(binary.LittleEndian.Uint32(l.param(t, 0))); m != w.m {
			t.Errorf("snapshot %d: M = %d, want %d", i+1, m, w.m)
		}
		if p := binary.LittleEndian.Uint64(l.param(t, 5)); p != result.Pointer {
			t.Errorf("snapshot %d: pointer = %#x, want its own value %#x", i+1, p, result.Pointer)
		}
	}

	f := c.finalized
	if f == nil || f.Args == nil || f.Args.Graph == nil {
		t.Fatal("finalized record has no graph account")
	}
	g := *f.Args.Graph
	want := graphArgsTotals{
		Instantiates: 3, KernelNodes: 6, Snapshots: 14, Recorded: 9,
		Updates: 5, Unmapped: 2, ExecUpdates: 1, Table: 8192, TableHighWater: 6,
		DeviceUpdatable: 1, DeviceLaunch: 1, ParamsError: 1, RuntimeUnread: 1,
		Absent: idleGraphs().Absent,
	}
	if !reflect.DeepEqual(g, want) {
		t.Errorf("graph account\n%+v\nwant\n%+v", g, want)
	}
	// Snapshots are not launches.
	if f.Args.Launches != 0 || f.Args.Recorded != 0 {
		t.Errorf("args launches %d recorded %d, want 0: the scenario launches nothing", f.Args.Launches, f.Args.Recorded)
	}
	if got := len(c.graphNodes); got != 28 {
		t.Errorf("got %d graph kernel records, want 28", got)
	}
}

// TestGraphArgsTableFull runs the graph-args scenario with room for two
// nodes: each node after that must be counted and recorded, at its
// instantiation, as table_full, and so must every update of it be
// unmapped, never silently missing.
func TestGraphArgsTableFull(t *testing.T) {
	bin := controlBinary(t, "-DGRAPH_NODES=2")
	_, status, captures := runBuilt(t, bin, []string{"CUDAPROF_ARGS=1"}, "graph-args")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	snaps := assembleSnapshots(t, c.graphArgs)
	full := 0
	for _, s := range snaps {
		if s.head.Absent == "table_full" {
			full++
			if s.head.Event != "instantiate" || s.head.NodeID == 0 {
				t.Errorf("table_full snapshot %d: event %s node %#x", s.head.Snapshot, s.head.Event, s.head.NodeID)
			}
		}
	}
	f := c.finalized
	if f == nil || f.Args == nil || f.Args.Graph == nil {
		t.Fatal("finalized record has no graph account")
	}
	g := f.Args.Graph
	// E1 fills the table with X1 and X2; X3, then X4, X6 and X5 find it full.
	if g.TableFull != 4 || full != 4 || g.Table != 2 || g.TableHighWater != 2 {
		t.Errorf("table_full counted %d, recorded %d, table %d high water %d; want 4, 4, 2, 2", g.TableFull, full, g.Table, g.TableHighWater)
	}
	if g.KernelNodes != 6 || g.Snapshots != uint64(len(snaps)) {
		t.Errorf("kernel nodes %d snapshots %d, journal holds %d; want 6 and the journal's", g.KernelNodes, g.Snapshots, len(snaps))
	}
}

// TestGraphArgsOff runs the graph-args scenario without argument capture,
// alone and beside module capture, which follows some of the same calls:
// the agent must ask the driver for no node's parameters and write no
// argument byte at all, and alone it must arm no graph callback.
func TestGraphArgsOff(t *testing.T) {
	for _, modules := range []string{"0", "1"} {
		t.Run("modules="+modules, func(t *testing.T) {
			result, status, captures := runEnv(t, []string{"CUDAPROF_MODULES=" + modules}, "graph-args")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			c := only(t, captures)
			if modules == "0" && (result.Fired != 0 || result.Clones != 0) {
				t.Errorf("stub delivered %d graph callbacks and %d clones with nothing asked for, want 0", result.Fired, result.Clones)
			}
			if result.NodeParamsCalls != 0 || result.ParamInfoCalls != 0 {
				t.Errorf("node params calls %d, param info calls %d, want 0", result.NodeParamsCalls, result.ParamInfoCalls)
			}
			if c.argBytes != 0 || len(c.graphArgs) != 0 || len(c.args) != 0 {
				t.Errorf("journal holds %d argument bytes in %d snapshot and %d launch records, want 0", c.argBytes, len(c.graphArgs), len(c.args))
			}
			if got := capabilityString(t, c, "graph_arg_capture"); got != "" {
				t.Errorf("capability graph_arg_capture = %q with capture off, want no field", got)
			}
			if f := c.finalized; f == nil || f.Args != nil {
				t.Errorf("finalized args = %+v, want null", f)
			}
			if got := len(c.graphNodes); got != 28 {
				t.Errorf("got %d graph kernel records, want 28: kernels are traced either way", got)
			}
		})
	}
}
