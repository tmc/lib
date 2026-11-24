package cudaprof

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"regexp"
	"slices"
	"sort"
	"strconv"
)

// A Stat is one kernel's launches.
type Stat struct {
	Kernel      string `json:"kernel"`
	Launches    int    `json:"launches"`
	SumNanos    int64  `json:"sum_ns"`
	MedianNanos int64  `json:"median_ns"`
	MinNanos    int64  `json:"min_ns"`
	MaxNanos    int64  `json:"max_ns"`

	Resources Resources `json:"resources"`
}

// MeanNanos returns the mean duration of one launch.
func (s Stat) MeanNanos() float64 {
	if s.Launches == 0 {
		return 0
	}
	return float64(s.SumNanos) / float64(s.Launches)
}

// A PerStep is a kernel's share of one workload step.
type PerStep struct {
	Steps    int     `json:"steps"`
	Launches float64 `json:"launches"`
	SumNanos float64 `json:"sum_ns"`
	// Whole reports whether the launch count is a multiple of Steps. When it
	// is false the kernel ran a different number of times in different steps.
	Whole bool `json:"whole"`
	// NSPerAcceptedToken is SumNanos divided by the window's accepted token
	// count when speculative decoding accepted token counts are present.
	NSPerAcceptedToken *float64 `json:"ns_per_accepted_token,omitempty"`
}

// PerStep divides s by a count of workload steps, which must be positive.
func (s Stat) PerStep(steps int) (PerStep, error) {
	if steps <= 0 {
		return PerStep{}, fmt.Errorf("step count %d is not positive", steps)
	}
	return PerStep{
		Steps:    steps,
		Launches: float64(s.Launches) / float64(steps),
		SumNanos: float64(s.SumNanos) / float64(steps),
		Whole:    s.Launches%steps == 0,
	}, nil
}

// WithAcceptedTokens returns a copy of p with NSPerAcceptedToken populated
// when acceptedTokens is positive. When acceptedTokens <= 0, p is returned
// unchanged so JSON output remains byte-identical when absent.
func (p PerStep) WithAcceptedTokens(sumNanos int64, acceptedTokens int) PerStep {
	if acceptedTokens > 0 {
		v := float64(sumNanos) / float64(acceptedTokens)
		p.NSPerAcceptedToken = &v
	}
	return p
}

// Kernels totals the kernel records of acts by key(name), or by name when key
// is nil. Records of other subtypes are ignored. The result is ordered by
// summed time, greatest first; see [ByLaunches]. A kernel record whose End
// precedes its Start is an error.
func Kernels(acts []timeline.Activity, key func(name string) string) ([]Stat, error) {
	type group struct {
		durations []int64
		res       resources
	}
	groups := make(map[string]*group)
	for _, a := range acts {
		if a.Subtype != "kernel" {
			continue
		}
		if a.End < a.Start {
			return nil, fmt.Errorf("kernel record %d of %s ends before it starts", a.Sequence, a.Journal)
		}
		k := a.Name
		if key != nil {
			k = key(a.Name)
		}
		g := groups[k]
		if g == nil {
			g = &group{}
			groups[k] = g
		}
		g.durations = append(g.durations, a.End-a.Start)
		g.res.add(a)
	}
	stats := make([]Stat, 0, len(groups))
	for k, g := range groups {
		slices.Sort(g.durations)
		s := Stat{
			Kernel:      k,
			Launches:    len(g.durations),
			MedianNanos: NearestRank(g.durations, 50),
			MinNanos:    g.durations[0],
			MaxNanos:    g.durations[len(g.durations)-1],
			Resources:   g.res.result(),
		}
		for _, d := range g.durations {
			s.SumNanos += d
		}
		stats = append(stats, s)
	}
	sort.Slice(stats, func(i, j int) bool {
		a, b := stats[i], stats[j]
		if a.SumNanos != b.SumNanos {
			return a.SumNanos > b.SumNanos
		}
		return a.Kernel < b.Kernel
	})
	return stats, nil
}

// ByLaunches reorders stats by launch count, greatest first. A kernel
// launched thousands of times for microseconds each ranks low by summed time
// and is still where the per-launch overhead is.
func ByLaunches(stats []Stat) {
	sort.SliceStable(stats, func(i, j int) bool {
		a, b := stats[i], stats[j]
		if a.Launches != b.Launches {
			return a.Launches > b.Launches
		}
		if a.SumNanos != b.SumNanos {
			return a.SumNanos > b.SumNanos
		}
		return a.Kernel < b.Kernel
	})
}

// Count returns the number of kernel records in acts whose name matches re.
// It counts the launches of a marker kernel that runs once per step.
func CountKernelStats(acts []timeline.Activity, re *regexp.Regexp) int {
	n := 0
	for _, a := range acts {
		if a.Subtype == "kernel" && re.MatchString(a.Name) {
			n++
		}
	}
	return n
}

// A Resource is one launch resource of a kernel over all of its launches.
// Known is false when any launch's record does not carry the value; Varies is
// true when the launches disagree, and Value is then the greatest.
type Resource struct {
	Value  uint32 `json:"value"`
	Known  bool   `json:"known"`
	Varies bool   `json:"varies,omitempty"`
}

// String returns the value, "varies (max N)" or "unknown". It never
// substitutes a default for a value the records do not hold.
func (r Resource) String() string {
	switch {
	case !r.Known:
		return "unknown"
	case r.Varies:
		return "varies (max " + strconv.FormatUint(uint64(r.Value), 10) + ")"
	}
	return strconv.FormatUint(uint64(r.Value), 10)
}

// Resources is what a kernel's launch records say it was launched with.
type Resources struct {
	RegistersPerThread Resource `json:"registers_per_thread"`
	StaticSharedBytes  Resource `json:"static_shared_bytes"`
	DynamicSharedBytes Resource `json:"dynamic_shared_bytes"`
	ThreadsPerBlock    Resource `json:"threads_per_block"`
}

type resource struct {
	n, missing int
	min, max   uint32
}

func (r *resource) add(v *uint32, zeroIsAbsent bool) {
	if v == nil || zeroIsAbsent && *v == 0 {
		r.missing++
		return
	}
	if r.n == 0 || *v < r.min {
		r.min = *v
	}
	r.max = max(r.max, *v)
	r.n++
}

func (r *resource) result() Resource {
	if r.n == 0 || r.missing > 0 {
		return Resource{}
	}
	return Resource{Value: r.max, Known: true, Varies: r.min != r.max}
}

type resources struct {
	registers, static, dynamic, threads resource
}

func (r *resources) add(a timeline.Activity) {
	// No kernel allocates zero registers or launches zero threads: a zero is
	// a record that did not carry the value. Zero shared memory is a value.
	r.registers.add(a.Registers, true)
	r.static.add(a.StaticSharedMemory, false)
	r.dynamic.add(a.SharedMemory, false)
	threads := uint32(a.Block[0] * a.Block[1] * a.Block[2])
	r.threads.add(&threads, true)
}

func (r *resources) result() Resources {
	return Resources{
		RegistersPerThread: r.registers.result(),
		StaticSharedBytes:  r.static.result(),
		DynamicSharedBytes: r.dynamic.result(),
		ThreadsPerBlock:    r.threads.result(),
	}
}

// A Replay is one replay of a CUDA graph.
type KernelStatReplay struct {
	Journal     string `json:"journal,omitempty"`
	GraphID     uint32 `json:"graph_id"`
	Correlation uint32 `json:"correlation"`

	// Start and End bound the replay on the device clock: the envelope
	// record when the capture has one, and otherwise the first node start
	// and the last node end. SpanNanos is End - Start.
	Start     int64 `json:"start_ns"`
	End       int64 `json:"end_ns"`
	SpanNanos int64 `json:"device_span_ns"`
	Envelope  bool  `json:"envelope"`

	// Nodes counts the kernel records that ran as nodes of this replay.
	// KernelSumNanos adds up their durations, counting overlap once per
	// node; KernelBusyNanos is the time at least one of them was running.
	// KernelOverlapNanos is KernelSumNanos - KernelBusyNanos, the time the
	// sum counts more than once because nodes ran at the same time, and
	// IdleNanos is SpanNanos - KernelBusyNanos, the part of the span in
	// which no node ran, so that
	//
	//	KernelSumNanos == SpanNanos + KernelOverlapNanos - IdleNanos
	//
	// All five are zero, and Resolved false, for a replay known only by
	// its envelope.
	Nodes              int   `json:"nodes"`
	KernelSumNanos     int64 `json:"kernel_sum_ns"`
	KernelBusyNanos    int64 `json:"kernel_busy_ns"`
	KernelOverlapNanos int64 `json:"kernel_overlap_ns"`
	IdleNanos          int64 `json:"idle_ns"`
	Resolved           bool  `json:"resolved"`
}

// ErrUnseparated reports node kernels that carry a graph id and no
// correlation id, so that one replay cannot be told from the next.
var ErrUnseparated = errors.New("graph node kernels carry no correlation id")

// Replays groups the kernel records of acts that ran as graph nodes by the
// replay that launched them, and adds the replays known only by an envelope
// record. Node kernels carry the correlation id of the graph launch that
// replayed them, which is what separates one replay from the next. The result
// is ordered by start.
func Replays(acts, envelopes []timeline.Activity) ([]KernelStatReplay, error) {
	type key struct {
		journal string
		graph   uint32
		corr    uint32
	}
	at := make(map[key]int)
	var out []KernelStatReplay
	var busy [][]timeline.Interval
	for _, a := range acts {
		if a.Subtype != "kernel" || a.GraphID == 0 {
			continue
		}
		if a.Correlation == 0 {
			return nil, fmt.Errorf("%w: record %d of %s, graph %d", ErrUnseparated, a.Sequence, a.Journal, a.GraphID)
		}
		if a.End < a.Start {
			return nil, fmt.Errorf("kernel record %d of %s ends before it starts", a.Sequence, a.Journal)
		}
		k := key{a.Journal, a.GraphID, a.Correlation}
		i, ok := at[k]
		if !ok {
			i = len(out)
			at[k] = i
			out = append(out, KernelStatReplay{Journal: a.Journal, GraphID: a.GraphID, Correlation: a.Correlation, Start: a.Start, End: a.End, Resolved: true})
			busy = append(busy, nil)
		}
		r := &out[i]
		r.Start, r.End = min(r.Start, a.Start), max(r.End, a.End)
		r.Nodes++
		r.KernelSumNanos += a.End - a.Start
		busy[i] = append(busy[i], timeline.Interval{Start: uint64(a.Start), End: uint64(a.End)})
	}
	for i := range out {
		out[i].KernelBusyNanos = int64(timeline.Union(busy[i]))
	}
	for _, e := range envelopes {
		if e.End < e.Start {
			return nil, fmt.Errorf("graph record %d of %s ends before it starts", e.Sequence, e.Journal)
		}
		if i, ok := at[key{e.Journal, e.GraphID, e.Correlation}]; ok && e.Correlation != 0 {
			out[i].Start, out[i].End, out[i].Envelope = e.Start, e.End, true
			continue
		}
		out = append(out, KernelStatReplay{Journal: e.Journal, GraphID: e.GraphID, Correlation: e.Correlation, Start: e.Start, End: e.End, Envelope: true})
	}
	for i := range out {
		r := &out[i]
		r.SpanNanos = r.End - r.Start
		if r.Resolved {
			r.KernelOverlapNanos = r.KernelSumNanos - r.KernelBusyNanos
			r.IdleNanos = r.SpanNanos - r.KernelBusyNanos
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out, nil
}

// A Graph summarizes the replays of one graph.
type KernelStatGraph struct {
	Journal string `json:"journal,omitempty"`
	GraphID uint32 `json:"graph_id"`
	Replays int    `json:"replays"`
	// Resolved counts the replays whose node kernels were recorded. The
	// kernel figures below cover those replays only.
	Resolved int `json:"resolved"`
	Nodes    int `json:"nodes"`

	SpanSumNanos    int64 `json:"device_span_sum_ns"`
	SpanMedianNanos int64 `json:"device_span_median_ns"`

	// ResolvedSpanSumNanos adds up the spans of the resolved replays, the
	// spans the kernel figures can be set against:
	//
	//	KernelSumNanos == ResolvedSpanSumNanos + KernelOverlapNanos - IdleNanos
	ResolvedSpanSumNanos int64 `json:"resolved_device_span_sum_ns"`

	KernelSumNanos       int64 `json:"kernel_sum_ns"`
	KernelSumMedianNanos int64 `json:"kernel_sum_median_ns"`
	KernelBusyNanos      int64 `json:"kernel_busy_ns"`
	KernelOverlapNanos   int64 `json:"kernel_overlap_ns"`
	IdleNanos            int64 `json:"idle_ns"`
}

// Graphs summarizes replays by graph, most replayed first.
func Graphs(replays []KernelStatReplay) []KernelStatGraph {
	type key struct {
		journal string
		graph   uint32
	}
	type group struct {
		g           KernelStatGraph
		spans, sums []int64
	}
	groups := make(map[key]*group)
	var order []*group
	for _, r := range replays {
		k := key{r.Journal, r.GraphID}
		g := groups[k]
		if g == nil {
			g = &group{g: KernelStatGraph{Journal: r.Journal, GraphID: r.GraphID}}
			groups[k] = g
			order = append(order, g)
		}
		g.g.Replays++
		g.g.SpanSumNanos += r.SpanNanos
		g.spans = append(g.spans, r.SpanNanos)
		if r.Resolved {
			g.g.Resolved++
			g.g.Nodes += r.Nodes
			g.g.KernelSumNanos += r.KernelSumNanos
			g.g.KernelBusyNanos += r.KernelBusyNanos
			g.g.KernelOverlapNanos += r.KernelOverlapNanos
			g.g.IdleNanos += r.IdleNanos
			g.g.ResolvedSpanSumNanos += r.SpanNanos
			g.sums = append(g.sums, r.KernelSumNanos)
		}
	}
	out := make([]KernelStatGraph, 0, len(order))
	for _, g := range order {
		slices.Sort(g.spans)
		slices.Sort(g.sums)
		g.g.SpanMedianNanos = NearestRank(g.spans, 50)
		g.g.KernelSumMedianNanos = NearestRank(g.sums, 50)
		out = append(out, g.g)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Replays != out[j].Replays {
			return out[i].Replays > out[j].Replays
		}
		if out[i].Journal != out[j].Journal {
			return out[i].Journal < out[j].Journal
		}
		return out[i].GraphID < out[j].GraphID
	})
	return out
}
