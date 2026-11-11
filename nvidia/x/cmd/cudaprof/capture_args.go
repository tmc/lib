package main

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// captureArgsJoin reports how much of a capture's kernel work carries the
// argument bytes it was launched with. Kernels is the denominator, every
// kernel record. WithArgs counts those joined by correlation id to a whole
// args record that holds bytes, and WithoutArgs the rest by why: the launch's
// absent reason, "no_record" (no args record), "incomplete" (a part missing),
// "no_params" (a kernel that takes none) or "no_bytes" (every parameter
// absent). The two partition Kernels. A launch the agent's args queue had no
// room for is "queue_full", or "no_record" if its drop list had none either;
// Producer.QueueFullUnlisted counts those. Paths splits WithArgs by how the
// arguments were passed, and Absent counts, among the joined kernels, the
// parameters and extra layouts the agent could not learn, by reason.
// Incomplete counts args records with a part missing, which join nothing.
// A complete record no kernel record named is CaptureOnly when the agent
// recorded its launch's stream as capturing ("capture":"active") or as
// holding an invalidated capture ("invalidated"): such a launch adds a node
// to a graph being captured, or fails, and runs nothing, so no kernel
// record can name it. Every other such record is Unjoined. Producer is the
// agent's own account.
//
// Graph, present when the agent recorded graph node snapshots, is the join
// of the kernels graph replays launched, which are among Kernels too.
type captureArgsJoin struct {
	Kernels     uint64             `json:"kernels"`
	WithArgs    uint64             `json:"with_args"`
	WithoutArgs map[string]uint64  `json:"without_args,omitempty"`
	Paths       map[string]uint64  `json:"paths,omitempty"`
	Absent      map[string]uint64  `json:"absent,omitempty"`
	Incomplete  uint64             `json:"incomplete,omitempty"`
	CaptureOnly uint64             `json:"capture_only,omitempty"`
	Unjoined    uint64             `json:"unjoined,omitempty"`
	Graph       *captureGraphJoin  `json:"graph,omitempty"`
	Producer    *captureArgsTotals `json:"producer,omitempty"`
}

// captureGraphJoin reports how many graph-launched kernel records carry
// their node's arguments. Kernels is the denominator, every kernel record
// with a graph node id; WithArgs and WithoutArgs partition it, the latter by
// reason:
//
//   - a snapshot's own absent reason, such as "exec_update" (a whole-graph
//     update since the node's last snapshot, whose pairing of nodes the API
//     does not define), "unmapped", "table_full", "runtime_node_params" or
//     "queue_full";
//   - "device_updatable", a node the device may update with no host call;
//   - "device_launch", a replay CUPTI marks as launched from the device, or,
//     where the kernel record does not say, any replay of a graph
//     instantiated for device launch;
//   - "no_snapshot", a node no snapshot names before the replay;
//   - "snapshot_lost", any replay at all when a snapshot is missing from the
//     journal, since the missing one could be an update of any node;
//   - "incomplete", a snapshot with a part missing.
//
// Snapshots counts the snapshot records, Updates those of a host update,
// ExecUpdates the whole-graph updates and Unmapped the updates of nodes the
// agent did not hold. Lost counts snapshot numbers the producer issued and
// the journal does not hold.
type captureGraphJoin struct {
	Kernels     uint64            `json:"kernels"`
	WithArgs    uint64            `json:"with_args"`
	WithoutArgs map[string]uint64 `json:"without_args,omitempty"`
	Snapshots   uint64            `json:"snapshots"`
	Updates     uint64            `json:"updates"`
	ExecUpdates uint64            `json:"exec_updates"`
	Unmapped    uint64            `json:"unmapped"`
	Lost        uint64            `json:"lost,omitempty"`
}

// captureArgsTotals is the finalized record's args object: the launches the
// agent saw, the ones it recorded and how, and every byte or launch a bound
// or an unknown size cost. Recorded, CaptureBound and Absent["queue_full"]
// partition Launches. NestedCaptured counts runtime launches whose own handle
// gave no layout, recorded instead by the driver launch the runtime made for
// them, and NestedAbsent those whose driver launch gave none either.
//
// Queue is the args queue's slots and QueueHighWater the most in use at
// once. QueueFullBytes is what the queue_full launches would have carried,
// and QueueFullUnlisted how many of them have no record. A journal from an
// agent older than the args queue has none of these.
type captureArgsTotals struct {
	Launches       uint64            `json:"launches"`
	Recorded       uint64            `json:"recorded"`
	Params         uint64            `json:"params"`
	Extra          uint64            `json:"extra"`
	Nested         uint64            `json:"nested"`
	NestedCaptured uint64            `json:"nested_captured"`
	NestedAbsent   uint64            `json:"nested_absent"`
	Bytes          uint64            `json:"bytes"`
	Truncated      uint64            `json:"truncated"`
	CaptureBound   uint64            `json:"capture_bound"`
	Records        uint64            `json:"records"`
	Uncached       uint64            `json:"uncached"`
	Absent         map[string]uint64 `json:"absent"`

	Queue             uint64 `json:"queue,omitempty"`
	QueueHighWater    uint64 `json:"queue_high_water,omitempty"`
	QueueFullBytes    uint64 `json:"queue_full_bytes,omitempty"`
	QueueFullUnlisted uint64 `json:"queue_full_unlisted,omitempty"`

	// Graph is the agent's account of graph node snapshots, absent when it
	// recorded none.
	Graph *captureGraphTotals `json:"graph,omitempty"`
}

// captureGraphTotals is the finalized record's account of graph node
// snapshots. Snapshots counts every snapshot numbered; Recorded those that
// hold bytes and a layout. Instantiates and KernelNodes count the
// instantiations seen and the kernel nodes they cloned, TableFull those of
// the nodes the agent's table of Table had no room for. QueueFullUnlisted
// snapshots have no record.
type captureGraphTotals struct {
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

// captureArgsPayload is one args record. A launch's first part carries the
// layout; every part carries its byte offset into the image.
type captureArgsPayload struct {
	Kind         string                    `json:"kind"`
	Correlation  uint32                    `json:"correlation"`
	Path         string                    `json:"path"`
	Size         uint64                    `json:"size"`
	FullSize     uint64                    `json:"full_size"`
	Params       []cudacapture.KernelParam `json:"params"`
	ParamsBeyond bool                      `json:"params_beyond"`
	Absent       string                    `json:"absent"`
	LayoutAbsent string                    `json:"layout_absent"`
	Capture      string                    `json:"capture"`
	Part         uint32                    `json:"part"`
	Offset       uint64                    `json:"offset"`
	Hex          string                    `json:"hex"`
	Last         bool                      `json:"last"`

	// A graph node snapshot's head.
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

// argSets reassembles args records while a journal is read. A launch whose
// parts arrive out of order or with a gap is broken and joins nothing: its
// bytes are not the launch's.
type argSets struct {
	launches  map[uint32]*argLaunch
	snapshots map[uint64]*argLaunch
}

type argLaunch struct {
	args   cudacapture.KernelArgs
	size   uint64
	hex    strings.Builder
	part   uint32
	done   bool
	broken bool

	// capture is the stream capture state the agent recorded at the
	// launch, "" when the stream was not capturing.
	capture string

	// A graph node snapshot's head, set by its first part.
	graph           *cudacapture.GraphNodeArgs
	deviceUpdatable bool
	deviceLaunch    bool
}

// add folds one args record into the sets.
func (s *argSets) add(raw []byte) error {
	var p captureArgsPayload
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("decode args record: %w", err)
	}
	var l *argLaunch
	put := func(l *argLaunch) {}
	switch p.Kind {
	case "args":
		if s.launches == nil {
			s.launches = map[uint32]*argLaunch{}
		}
		l = s.launches[p.Correlation]
		put = func(l *argLaunch) { s.launches[p.Correlation] = l }
	case "graph_args":
		if p.Snapshot == 0 {
			return fmt.Errorf("graph args record without a snapshot number")
		}
		if s.snapshots == nil {
			s.snapshots = map[uint64]*argLaunch{}
		}
		l = s.snapshots[p.Snapshot]
		put = func(l *argLaunch) { s.snapshots[p.Snapshot] = l }
	default:
		return fmt.Errorf("untyped args record")
	}
	if p.Part == 0 {
		if p.Path != "params" && p.Path != "extra" {
			return fmt.Errorf("args record for correlation %d has path %q", p.Correlation, p.Path)
		}
		if l != nil {
			// Correlation ids are per process and do not repeat, nor do
			// snapshot numbers; a second first part says two claimed one.
			l.broken = true
			return nil
		}
		l = &argLaunch{size: p.Size, args: cudacapture.KernelArgs{
			Path:         p.Path,
			FullSize:     p.FullSize,
			Params:       p.Params,
			ParamsBeyond: p.ParamsBeyond,
			Absent:       p.Absent,
			LayoutAbsent: p.LayoutAbsent,
		}, capture: p.Capture}
		if p.Kind == "graph_args" {
			l.graph = &cudacapture.GraphNodeArgs{
				Snapshot:       p.Snapshot,
				Event:          p.Event,
				Correlation:    p.Correlation,
				ExecID:         p.ExecID,
				NodeID:         p.NodeID,
				TemplateNodeID: p.TemplateNodeID,
				ToolsID:        p.ToolsID,
				Function:       p.Function,
				ModuleID:       p.ModuleID,
				Grid:           p.Grid,
				Block:          p.Block,
				SharedMemory:   p.SharedMemory,
			}
			l.deviceUpdatable = p.DeviceUpdatable
			l.deviceLaunch = p.DeviceLaunch
		}
		put(l)
	} else if l == nil || l.done || p.Part != l.part+1 {
		if l == nil {
			l = &argLaunch{}
			put(l)
		}
		l.broken = true
		return nil
	}
	if p.Offset != uint64(l.hex.Len()/2) || len(p.Hex)%2 != 0 {
		l.broken = true
		return nil
	}
	l.hex.WriteString(p.Hex)
	l.part = p.Part
	l.done = p.Last
	return nil
}

// captureOnly reports whether the agent recorded the launch's stream as
// capturing or as holding an invalidated capture: a launch that runs nothing.
func (l *argLaunch) captureOnly() bool {
	return l.capture == "active" || l.capture == "invalidated"
}

// complete reports whether every part of the launch arrived.
func (l *argLaunch) complete() bool {
	return l.done && !l.broken && uint64(l.hex.Len()/2) == l.size
}

// joinKernelArgs attaches each kernel record's arguments by correlation id
// and reports the join. It runs once the journal is read.
func joinKernelArgs(sets argSets, activities []captureActivity, producer *captureArgsTotals) captureArgsJoin {
	j := captureArgsJoin{Producer: producer}
	joined := map[uint32]bool{}
	var graphs *graphTimeline
	if len(sets.snapshots) > 0 || producer != nil && producer.Graph != nil {
		graphs = newGraphTimeline(sets.snapshots, producer)
		j.Graph = &graphs.join
	}
	for i := range activities {
		a := &activities[i]
		if a.Subtype != "kernel" {
			continue
		}
		j.Kernels++
		if graphs != nil && a.GraphNodeID != 0 {
			args, why := graphs.args(a)
			j.Graph.Kernels++
			if args == nil {
				countReason(&j.WithoutArgs, why)
				countReason(&j.Graph.WithoutArgs, why)
				continue
			}
			a.Args = args
			j.WithArgs++
			j.Graph.WithArgs++
			countReason(&j.Paths, args.Path)
			countArgsAbsent(&j, args)
			continue
		}
		l := sets.launches[a.Correlation]
		if l == nil || a.Correlation == 0 {
			countReason(&j.WithoutArgs, "no_record")
			continue
		}
		if !l.complete() {
			countReason(&j.WithoutArgs, "incomplete")
			continue
		}
		args := l.args
		args.Hex = l.hex.String()
		a.Args = &args
		joined[a.Correlation] = true
		switch {
		case args.Absent != "":
			countReason(&j.WithoutArgs, args.Absent)
		case args.Hex != "":
			j.WithArgs++
			countReason(&j.Paths, args.Path)
		case args.Path == "params" && args.Params != nil && len(args.Params) == 0:
			countReason(&j.WithoutArgs, "no_params")
		default:
			countReason(&j.WithoutArgs, "no_bytes")
		}
		countArgsAbsent(&j, &args)
	}
	for c, l := range sets.launches {
		switch {
		case !l.complete():
			j.Incomplete++
		case joined[c]:
		case l.captureOnly():
			j.CaptureOnly++
		default:
			j.Unjoined++
		}
	}
	return j
}

// countArgsAbsent counts, for a joined kernel, the parameters and layout its
// arguments are missing.
func countArgsAbsent(j *captureArgsJoin, args *cudacapture.KernelArgs) {
	if args.LayoutAbsent != "" {
		countReason(&j.Absent, args.LayoutAbsent)
	}
	for _, p := range args.Params {
		if p.Absent != "" {
			countReason(&j.Absent, p.Absent)
		}
	}
	if args.ParamsBeyond {
		countReason(&j.Absent, "param_limit")
	}
}

// graphTimeline orders a capture's graph node snapshots for the join: each
// node's snapshots, and each executable graph's whole-graph updates, by the
// correlation id of the call that took them.
//
// A replay's kernels all carry the correlation id of its cuGraphLaunch,
// and CUDA numbers API calls in the order they are made, so the parameters
// a replayed node ran with are those of its latest snapshot whose call came
// before the replay's: a lower correlation id. A snapshot never applies to
// a replay launched before its call.
type graphTimeline struct {
	nodes  map[uint64][]*argLaunch // by executable node id
	execs  map[uint32][]uint32     // whole-graph update correlations, by executable graph id
	broken map[uint64][]uint32     // correlations of a node's incomplete snapshots
	lost   bool
	join   captureGraphJoin
}

func newGraphTimeline(snapshots map[uint64]*argLaunch, producer *captureArgsTotals) *graphTimeline {
	g := &graphTimeline{nodes: map[uint64][]*argLaunch{}, execs: map[uint32][]uint32{}, broken: map[uint64][]uint32{}}
	var highest uint64
	for n, l := range snapshots {
		highest = max(highest, n)
		if l.graph == nil {
			// Only later parts: its head, and so its node, are lost.
			g.lost = true
			continue
		}
		g.join.Snapshots++
		h := l.graph
		switch {
		case h.Event == "exec_update":
			g.join.ExecUpdates++
			g.execs[h.ExecID] = append(g.execs[h.ExecID], h.Correlation)
			continue
		case l.args.Absent == "unmapped":
			g.join.Unmapped++
		case h.Event != "instantiate":
			g.join.Updates++
		}
		if h.NodeID == 0 {
			continue
		}
		if !l.complete() {
			g.broken[h.NodeID] = append(g.broken[h.NodeID], h.Correlation)
		}
		g.nodes[h.NodeID] = append(g.nodes[h.NodeID], l)
	}
	issued := highest
	if producer != nil && producer.Graph != nil {
		issued = max(issued, producer.Graph.Snapshots)
	}
	if n := uint64(len(snapshots)); n < issued {
		g.join.Lost = issued - n
		g.lost = true
	}
	for _, s := range g.nodes {
		sort.Slice(s, func(i, j int) bool {
			if s[i].graph.Correlation != s[j].graph.Correlation {
				return s[i].graph.Correlation < s[j].graph.Correlation
			}
			return s[i].graph.Snapshot < s[j].graph.Snapshot
		})
	}
	return g
}

// args returns the arguments of a graph-launched kernel record, or nil and
// why it has none.
func (g *graphTimeline) args(a *captureActivity) (*cudacapture.KernelArgs, string) {
	if g.lost {
		return nil, "snapshot_lost"
	}
	if a.DeviceLaunched != nil && *a.DeviceLaunched {
		return nil, "device_launch"
	}
	var s *argLaunch
	for _, l := range g.nodes[a.GraphNodeID] {
		if l.graph.Correlation >= a.Correlation {
			break
		}
		s = l
	}
	if s == nil {
		return nil, "no_snapshot"
	}
	h := s.graph
	for _, c := range g.execs[h.ExecID] {
		if c > h.Correlation && c < a.Correlation {
			return nil, "exec_update"
		}
	}
	switch {
	case !s.complete():
		return nil, "incomplete"
	case s.args.Absent != "":
		return nil, s.args.Absent
	case s.deviceUpdatable:
		return nil, "device_updatable"
	case s.deviceLaunch && a.DeviceLaunched == nil:
		return nil, "device_launch"
	case s.hex.Len() == 0:
		return nil, "no_bytes"
	}
	args := s.args
	args.Hex = s.hex.String()
	graph := *h
	args.Graph = &graph
	return &args, ""
}

func countReason(m *map[string]uint64, key string) {
	if *m == nil {
		*m = map[string]uint64{}
	}
	(*m)[key]++
}

// add accumulates o into j, for a capture merged from several processes.
func (j *captureArgsJoin) add(o *captureArgsJoin) {
	if o == nil {
		return
	}
	j.Kernels += o.Kernels
	j.WithArgs += o.WithArgs
	for k, n := range o.WithoutArgs {
		j.WithoutArgs = addCount(j.WithoutArgs, k, n)
	}
	j.Incomplete += o.Incomplete
	j.CaptureOnly += o.CaptureOnly
	j.Unjoined += o.Unjoined
	for k, n := range o.Paths {
		j.Paths = addCount(j.Paths, k, n)
	}
	for k, n := range o.Absent {
		j.Absent = addCount(j.Absent, k, n)
	}
	if g := o.Graph; g != nil {
		if j.Graph == nil {
			j.Graph = &captureGraphJoin{}
		}
		h := j.Graph
		h.Kernels += g.Kernels
		h.WithArgs += g.WithArgs
		for k, n := range g.WithoutArgs {
			h.WithoutArgs = addCount(h.WithoutArgs, k, n)
		}
		h.Snapshots += g.Snapshots
		h.Updates += g.Updates
		h.ExecUpdates += g.ExecUpdates
		h.Unmapped += g.Unmapped
		h.Lost += g.Lost
	}
	if p := o.Producer; p != nil {
		if j.Producer == nil {
			j.Producer = &captureArgsTotals{}
		}
		q := j.Producer
		q.Launches += p.Launches
		q.Recorded += p.Recorded
		q.Params += p.Params
		q.Extra += p.Extra
		q.Nested += p.Nested
		q.NestedCaptured += p.NestedCaptured
		q.NestedAbsent += p.NestedAbsent
		q.Bytes += p.Bytes
		q.Truncated += p.Truncated
		q.CaptureBound += p.CaptureBound
		q.Records += p.Records
		q.Uncached += p.Uncached
		q.Queue = max(q.Queue, p.Queue)
		q.QueueHighWater = max(q.QueueHighWater, p.QueueHighWater)
		q.QueueFullBytes += p.QueueFullBytes
		q.QueueFullUnlisted += p.QueueFullUnlisted
		for k, n := range p.Absent {
			q.Absent = addCount(q.Absent, k, n)
		}
		if g := p.Graph; g != nil {
			if q.Graph == nil {
				q.Graph = &captureGraphTotals{}
			}
			r := q.Graph
			r.Instantiates += g.Instantiates
			r.KernelNodes += g.KernelNodes
			r.Snapshots += g.Snapshots
			r.Recorded += g.Recorded
			r.Updates += g.Updates
			r.Unmapped += g.Unmapped
			r.ExecUpdates += g.ExecUpdates
			r.Table = max(r.Table, g.Table)
			r.TableHighWater = max(r.TableHighWater, g.TableHighWater)
			r.TableFull += g.TableFull
			r.DeviceUpdatable += g.DeviceUpdatable
			r.DeviceLaunch += g.DeviceLaunch
			r.ParamsError += g.ParamsError
			r.RuntimeUnread += g.RuntimeUnread
			r.CaptureBound += g.CaptureBound
			r.QueueFull += g.QueueFull
			r.QueueFullUnlisted += g.QueueFullUnlisted
			for k, n := range g.Absent {
				r.Absent = addCount(r.Absent, k, n)
			}
		}
	}
}

func addCount(m map[string]uint64, k string, n uint64) map[string]uint64 {
	if m == nil {
		m = map[string]uint64{}
	}
	m[k] += n
	return m
}

// argsNote is the headline's line about argument coverage: the share of
// kernel records that carry argument bytes, by path, why the others carry
// none, and every reason bytes are missing from the rest.
func argsNote(j *captureArgsJoin) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%d of %d kernel record(s) carry their argument bytes (params %d, extra %d)",
		j.WithArgs, j.Kernels, j.Paths["params"], j.Paths["extra"])
	if without := j.Kernels - j.WithArgs; without > 0 {
		var why []string
		for _, k := range sortedKeys(j.WithoutArgs) {
			why = append(why, fmt.Sprintf("%d %s", j.WithoutArgs[k], k))
		}
		fmt.Fprintf(&b, "; %d without: %s", without, strings.Join(why, ", "))
	}
	var gaps []string
	for _, k := range sortedKeys(j.Absent) {
		gaps = append(gaps, fmt.Sprintf("%d %s", j.Absent[k], k))
	}
	if j.Incomplete > 0 {
		gaps = append(gaps, fmt.Sprintf("%d args record(s) missing a part", j.Incomplete))
	}
	if p := j.Producer; p != nil {
		if p.CaptureBound > 0 {
			gaps = append(gaps, fmt.Sprintf("%d launch(es) past the capture's argument budget", p.CaptureBound))
		}
		if p.Truncated > 0 {
			gaps = append(gaps, fmt.Sprintf("%d launch(es) cut by the per-launch bound", p.Truncated))
		}
		if n := p.Absent["queue_full"]; n > 0 {
			gaps = append(gaps, fmt.Sprintf("%d launch(es) the args queue of %d had no room for (%d bytes, %d with no record)", n, p.Queue, p.QueueFullBytes, p.QueueFullUnlisted))
		}
	}
	if len(gaps) > 0 {
		fmt.Fprintf(&b, "; absent: %s", strings.Join(gaps, ", "))
	}
	if g := j.Graph; g != nil && (g.Kernels > 0 || g.Snapshots > 0) {
		fmt.Fprintf(&b, "; graph: %d of %d replayed kernel record(s) carry their node's arguments", g.WithArgs, g.Kernels)
		if without := g.Kernels - g.WithArgs; without > 0 {
			var why []string
			for _, k := range sortedKeys(g.WithoutArgs) {
				why = append(why, fmt.Sprintf("%d %s", g.WithoutArgs[k], k))
			}
			fmt.Fprintf(&b, " (%d without: %s)", without, strings.Join(why, ", "))
		}
		fmt.Fprintf(&b, ", from %d snapshot(s): %d update(s), %d whole-graph update(s), %d of node(s) not held", g.Snapshots, g.Updates, g.ExecUpdates, g.Unmapped)
		if g.Lost > 0 {
			fmt.Fprintf(&b, ", %d lost", g.Lost)
		}
		if p := j.Producer; p != nil && p.Graph != nil && p.Graph.TableFull > 0 {
			fmt.Fprintf(&b, ", %d node(s) past the agent's table of %d", p.Graph.TableFull, p.Graph.Table)
		}
	}
	return b.String()
}

func sortedKeys(m map[string]uint64) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
