package cudaprof

import (
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// A PartitionKey names what a [Partitioning] splits a device's activity by.
//
// A partition is keyed only by what the journal records. Every kernel,
// memcpy and memset record carries the CUPTI context and stream it ran on,
// so those are the keys. Whether a context is a green context, and how many
// SMs it was given, is not recorded, and a partition says nothing about
// either: two green contexts are told apart only as far as their CUPTI
// context or stream ids differ.
type PartitionKey string

// The partition keys.
const (
	// PartitionStream keys a partition by the process generation, context
	// and stream a record names.
	PartitionStream PartitionKey = "stream"
	// PartitionContext keys a partition by the process generation and
	// context a record names, merging the streams of the context.
	PartitionContext PartitionKey = "context"
)

// partitionMeaning states what each key identifies and what it does not.
var partitionMeaning = map[PartitionKey]string{
	PartitionStream:  "CUPTI stream id within its context and process generation; green-context identity and SM count are not recorded",
	PartitionContext: "CUPTI context id within its process generation; whether a context is a green context, and its SM count, are not recorded",
}

// A Partitioning is a device's recorded activity split into partitions,
// each measured over the window of the whole device.
//
// UnionNanos is the measure of the union of every partition's busy time and
// equals the device's [GapStats.ActiveNanos]: the partitions split the device's
// occupancy, they do not add to it.
type Partitioning struct {
	Key PartitionKey `json:"key"`
	// Meaning states what the key identifies and what it leaves out.
	Meaning string `json:"meaning"`
	// SpanNanos is the window every partition is measured over: the
	// device's [GapStats.SpanNanos], set-aside time excluded.
	SpanNanos  int64       `json:"span_ns"`
	Partitions []Partition `json:"partitions"`
	// UnionNanos is the time at least one partition was busy.
	UnionNanos int64 `json:"union_busy_ns"`
	// ConcurrentNanos is the time two or more partitions were busy.
	ConcurrentNanos int64 `json:"concurrent_ns"`
	// MaxConcurrent is the most partitions busy at one instant.
	MaxConcurrent int `json:"max_concurrent"`
}

// A Partition is the recorded activity of one partition of a device.
type Partition struct {
	Journal string `json:"journal"`
	Context uint32 `json:"context"`
	// Streams are the streams the partition's records ran on, in order: one
	// for a stream partition, every stream of the context for a context one.
	Streams    []uint32 `json:"streams"`
	Activities int      `json:"activities"`
	// BusyNanos is the measure of the union of the partition's kernel,
	// memcpy and memset intervals.
	BusyNanos int64 `json:"busy_ns"`
	// IdleNanos is the window less BusyNanos: time the partition had no
	// recorded work, whether or not another partition did.
	IdleNanos int64 `json:"idle_ns"`
	// OverlapNanos is the part of BusyNanos during which at least one other
	// partition was busy too. With two partitions it is the measure of the
	// intersection of their busy time, the same for both.
	OverlapNanos int64 `json:"overlap_ns"`
}

// Partitions splits acts by key and measures each partition against the
// window of acts as a whole: from the first start to the last end, less the
// intervals of aside lying inside it, as [AnalyzeGaps] measures a device. The
// activities of acts are taken to be on one device, and those overlapping
// an interval of aside should already be left out, as [AnalyzeGaps] does.
func Partitions(acts []timeline.Activity, key PartitionKey, aside []timeline.Span) (*Partitioning, error) {
	if _, ok := partitionMeaning[key]; !ok {
		return nil, fmt.Errorf("unknown partition key %q", key)
	}
	if len(acts) == 0 {
		return nil, nil
	}
	sorted := append([]timeline.Activity(nil), acts...)
	sortActivities(sorted)
	merged := mergeIntervals(sorted)
	span := merged[len(merged)-1].end - merged[0].start
	for _, m := range withAside(merged, aside) {
		if m.aside {
			span -= m.end - m.start
		}
	}
	return partition(sorted, key, span), nil
}

func sortActivities(acts []timeline.Activity) {
	sort.SliceStable(acts, func(i, j int) bool {
		a, b := acts[i], acts[j]
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		return a.End < b.End
	})
}

// partition is Partitions over acts sorted by start then end, with the
// window's span already measured.
func partition(acts []timeline.Activity, key PartitionKey, span int64) *Partitioning {
	type id struct {
		journal         string
		context, stream uint32
	}
	idOf := func(a timeline.Activity) id {
		k := id{a.Journal, a.Context, a.Stream}
		if key == PartitionContext {
			k.stream = 0
		}
		return k
	}
	byID := make(map[id][]timeline.Activity)
	for _, a := range acts {
		k := idOf(a)
		byID[k] = append(byID[k], a)
	}
	ids := make([]id, 0, len(byID))
	for k := range byID {
		ids = append(ids, k)
	}
	sort.Slice(ids, func(i, j int) bool {
		a, b := ids[i], ids[j]
		if a.journal != b.journal {
			return a.journal < b.journal
		}
		if a.context != b.context {
			return a.context < b.context
		}
		return a.stream < b.stream
	})

	p := &Partitioning{Key: key, Meaning: partitionMeaning[key], SpanNanos: span}
	// The busy time of a partition is mergeIntervals over its records, as
	// the device's is over all of them. The sweep below then walks the
	// partitions' merged intervals together: each partition is busy or not
	// at any instant, so the count of busy partitions is exact.
	type edge struct {
		t     int64
		part  int
		delta int
	}
	var edges []edge
	for i, k := range ids {
		recs := byID[k]
		part := Partition{Journal: k.journal, Context: k.context, Activities: len(recs)}
		seen := make(map[uint32]bool)
		for _, a := range recs {
			if !seen[a.Stream] {
				seen[a.Stream] = true
				part.Streams = append(part.Streams, a.Stream)
			}
		}
		sort.Slice(part.Streams, func(i, j int) bool { return part.Streams[i] < part.Streams[j] })
		for _, m := range mergeIntervals(recs) {
			part.BusyNanos += m.end - m.start
			edges = append(edges, edge{m.start, i, +1}, edge{m.end, i, -1})
		}
		part.IdleNanos = span - part.BusyNanos
		p.Partitions = append(p.Partitions, part)
	}
	// A partition's own intervals neither touch nor overlap, but one may
	// have no duration; its start is taken before its end.
	sort.Slice(edges, func(i, j int) bool {
		if edges[i].t != edges[j].t {
			return edges[i].t < edges[j].t
		}
		return edges[i].delta > edges[j].delta
	})

	// busy lists the partitions busy now; at[i] is i's place in it, or -1.
	var busy []int
	at := make([]int, len(ids))
	for i := range at {
		at[i] = -1
	}
	for i := 0; i < len(edges); {
		t := edges[i].t
		for ; i < len(edges) && edges[i].t == t; i++ {
			e := edges[i]
			if e.delta > 0 {
				at[e.part] = len(busy)
				busy = append(busy, e.part)
				continue
			}
			j := at[e.part]
			last := busy[len(busy)-1]
			busy[j], at[last] = last, j
			busy = busy[:len(busy)-1]
			at[e.part] = -1
		}
		if len(busy) > p.MaxConcurrent {
			p.MaxConcurrent = len(busy)
		}
		if len(busy) == 0 || i == len(edges) {
			continue
		}
		d := edges[i].t - t
		p.UnionNanos += d
		if len(busy) < 2 {
			continue
		}
		p.ConcurrentNanos += d
		for _, b := range busy {
			p.Partitions[b].OverlapNanos += d
		}
	}
	return p
}
