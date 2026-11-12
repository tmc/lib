package kernelstat

import (
	"errors"
	"fmt"
	"slices"
	"sort"

	"github.com/tmc/lib/nvidia/x/cudaprof/quantile"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
)

// A CodeSize is the size of the code one kernel launch ran: ID names the
// code, so that two launches of one kernel in one module image have the
// same ID, and TextBytes is its size. Known is false when the size could not
// be read, as for a kernel whose module image the capture does not hold.
type CodeSize struct {
	ID        string
	TextBytes uint64
	Known     bool
}

// A CodeFunc returns the code a kernel record ran.
type CodeFunc func(timeline.Activity) CodeSize

// A Footprint is the distinct code a set of launches ran. TextBytes adds up
// the size of each distinct kernel once, however often it was launched.
// Unknown counts the distinct kernels whose size is not known: when it is
// not zero, TextBytes is a lower bound.
type Footprint struct {
	Kernels   int    `json:"kernels"`
	TextBytes uint64 `json:"text_bytes"`
	Unknown   int    `json:"unknown_kernels"`
}

// CodeFootprint returns the footprint of the kernel records of acts.
func CodeFootprint(acts []timeline.Activity, code CodeFunc) Footprint {
	var f Footprint
	seen := make(map[string]bool)
	for _, a := range acts {
		if a.Subtype != "kernel" {
			continue
		}
		c := code(a)
		if seen[c.ID] {
			continue
		}
		seen[c.ID] = true
		f.Kernels++
		if c.Known {
			f.TextBytes += c.TextBytes
		} else {
			f.Unknown++
		}
	}
	return f
}

// A Reuse is how far apart the launches of one kernel's code were.
//
// A reuse is a launch of code that was launched before. Its distance is the
// distinct other code launched in between: the text bytes of each other
// kernel that started after the previous launch of this one and before this
// launch, each counted once. It is what had to pass through the instruction
// path between two uses, so a kernel launched back to back has distance
// zero. Launches counts the launches in between, repeats included.
//
// LowerBound reports that a kernel of unknown size ran inside some reuse of
// this one, so that the byte figures are lower bounds.
type Reuse struct {
	ID             string `json:"-"`
	Reuses         int    `json:"reuses"`
	MedianBytes    uint64 `json:"median_bytes"`
	MaxBytes       uint64 `json:"max_bytes"`
	MedianLaunches int    `json:"median_launches"`
	MaxLaunches    int    `json:"max_launches"`
	LowerBound     bool   `json:"lower_bound,omitempty"`
}

// ReuseDistances returns the reuse of each distinct code the kernel records
// of acts ran, by [CodeSize.ID]. Launches are ordered by start. Code
// launched once has no reuse and a zero Reuse.
func ReuseDistances(acts []timeline.Activity, code CodeFunc) map[string]Reuse {
	var launches []timeline.Activity
	for _, a := range acts {
		if a.Subtype == "kernel" {
			launches = append(launches, a)
		}
	}
	sort.SliceStable(launches, func(i, j int) bool { return launches[i].Start < launches[j].Start })

	type state struct {
		size       CodeSize
		last       int // index of the latest launch, -1 before the first
		bytes      []uint64
		between    []int
		lowerBound bool
	}
	states := make(map[string]*state)
	// recent holds each code once, the most recently launched last, so the
	// code launched since some launch is a suffix of it.
	var recent []*state
	for i, a := range launches {
		c := code(a)
		s := states[c.ID]
		if s == nil {
			s = &state{size: c, last: -1}
			states[c.ID] = s
		}
		if s.last >= 0 {
			at := slices.Index(recent, s)
			var bytes uint64
			for _, other := range recent[at+1:] {
				if other.size.Known {
					bytes += other.size.TextBytes
				} else {
					s.lowerBound = true
				}
			}
			s.bytes = append(s.bytes, bytes)
			s.between = append(s.between, i-s.last-1)
			recent = slices.Delete(recent, at, at+1)
		}
		recent = append(recent, s)
		s.last = i
	}
	out := make(map[string]Reuse, len(states))
	for id, s := range states {
		r := Reuse{ID: id, Reuses: len(s.bytes), LowerBound: s.lowerBound}
		if r.Reuses > 0 {
			slices.Sort(s.bytes)
			slices.Sort(s.between)
			r.MedianBytes, r.MaxBytes = quantile.NearestRank(s.bytes, 50), s.bytes[len(s.bytes)-1]
			r.MedianLaunches, r.MaxLaunches = quantile.NearestRank(s.between, 50), s.between[len(s.between)-1]
		}
		out[id] = r
	}
	return out
}

// ReplayNodes is the kernel records that ran as the nodes of one replay of a
// graph, ordered by start.
type ReplayNodes struct {
	Journal     string
	GraphID     uint32
	Correlation uint32
	Nodes       []timeline.Activity
}

// Nodes groups the kernel records of acts that ran as graph nodes by replay,
// as [Replays] does, in order of each replay's first node.
func Nodes(acts []timeline.Activity) ([]ReplayNodes, error) {
	type key struct {
		journal string
		graph   uint32
		corr    uint32
	}
	at := make(map[key]int)
	var out []ReplayNodes
	for _, a := range acts {
		if a.Subtype != "kernel" || a.GraphID == 0 {
			continue
		}
		if a.Correlation == 0 {
			return nil, fmt.Errorf("%w: record %d of %s, graph %d", ErrUnseparated, a.Sequence, a.Journal, a.GraphID)
		}
		k := key{a.Journal, a.GraphID, a.Correlation}
		i, ok := at[k]
		if !ok {
			i = len(out)
			at[k] = i
			out = append(out, ReplayNodes{Journal: a.Journal, GraphID: a.GraphID, Correlation: a.Correlation})
		}
		out[i].Nodes = append(out[i].Nodes, a)
	}
	for i := range out {
		nodes := out[i].Nodes
		sort.SliceStable(nodes, func(a, b int) bool { return nodes[a].Start < nodes[b].Start })
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Nodes[0].Start < out[j].Nodes[0].Start })
	return out, nil
}

// An Edge is two nodes of a graph that started one after the other in its
// replays: To is the next node to start after From. It is adjacency in
// time, which the records give, and not a dependency edge of the graph,
// which they do not.
//
// A replay overlaps on the edge by From's end less To's start when To
// started before From ended, as a node launched with programmatic dependent
// launch can, and by zero otherwise; it leaves a gap of To's start less
// From's end when that is positive. Replays counts the replays in which the
// two were adjacent, and Overlapped those of them that overlapped.
type Edge struct {
	Journal string `json:"journal,omitempty"`
	GraphID uint32 `json:"graph_id"`
	// Position is the median index of From among its replay's nodes.
	Position   int    `json:"position"`
	From       uint64 `json:"from_node"`
	To         uint64 `json:"to_node"`
	FromKernel string `json:"from_kernel"`
	ToKernel   string `json:"to_kernel"`

	Replays            int   `json:"replays"`
	Overlapped         int   `json:"overlapped"`
	OverlapMedianNanos int64 `json:"overlap_median_ns"`
	OverlapMaxNanos    int64 `json:"overlap_max_ns"`
	GapMedianNanos     int64 `json:"gap_median_ns"`
}

// ErrUnordered reports node records that do not identify their node, so
// that a node of one replay cannot be matched with the same node of the
// next and no figure can be taken over replays.
var ErrUnordered = errors.New("graph node kernels do not identify their node")

// Edges measures the overlap between consecutive nodes of each graph over
// its replays. It needs every node record to carry the id of its node, and
// a replay to run a node once; it returns [ErrUnordered] otherwise. Edges
// are ordered by graph and then by position.
func Edges(replays []ReplayNodes) ([]Edge, error) {
	type key struct {
		journal  string
		graph    uint32
		from, to uint64
	}
	type group struct {
		e                        Edge
		overlaps, gaps, position []int64
	}
	groups := make(map[key]*group)
	var order []*group
	for _, r := range replays {
		seen := make(map[uint64]bool, len(r.Nodes))
		for _, n := range r.Nodes {
			if n.GraphNodeID == 0 {
				return nil, fmt.Errorf("%w: record %d of %s, graph %d, has no node id", ErrUnordered, n.Sequence, n.Journal, r.GraphID)
			}
			if seen[n.GraphNodeID] {
				return nil, fmt.Errorf("%w: node %d ran twice in one replay of graph %d", ErrUnordered, n.GraphNodeID, r.GraphID)
			}
			seen[n.GraphNodeID] = true
		}
		for i := 0; i+1 < len(r.Nodes); i++ {
			from, to := r.Nodes[i], r.Nodes[i+1]
			k := key{r.Journal, r.GraphID, from.GraphNodeID, to.GraphNodeID}
			g := groups[k]
			if g == nil {
				g = &group{e: Edge{Journal: r.Journal, GraphID: r.GraphID, From: from.GraphNodeID, To: to.GraphNodeID, FromKernel: from.Name, ToKernel: to.Name}}
				groups[k] = g
				order = append(order, g)
			}
			d := from.End - to.Start
			g.overlaps = append(g.overlaps, max(d, 0))
			g.gaps = append(g.gaps, max(-d, 0))
			g.position = append(g.position, int64(i))
			if d > 0 {
				g.e.Overlapped++
			}
		}
	}
	out := make([]Edge, 0, len(order))
	for _, g := range order {
		slices.Sort(g.overlaps)
		slices.Sort(g.gaps)
		slices.Sort(g.position)
		g.e.Replays = len(g.overlaps)
		g.e.OverlapMedianNanos = quantile.NearestRank(g.overlaps, 50)
		g.e.OverlapMaxNanos = g.overlaps[len(g.overlaps)-1]
		g.e.GapMedianNanos = quantile.NearestRank(g.gaps, 50)
		g.e.Position = int(quantile.NearestRank(g.position, 50))
		out = append(out, g.e)
	}
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i], out[j]
		switch {
		case a.Journal != b.Journal:
			return a.Journal < b.Journal
		case a.GraphID != b.GraphID:
			return a.GraphID < b.GraphID
		case a.Position != b.Position:
			return a.Position < b.Position
		case a.From != b.From:
			return a.From < b.From
		}
		return a.To < b.To
	})
	return out, nil
}
