package iteration

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"sort"
)

// Boundary sources of the launch gate (see [Report.Boundaries]).
const (
	// DeviceStart assigns each kernel to the iteration its device start
	// falls in.
	DeviceStart = "device-start"
	// NVTXStep assigns each kernel to the step it was submitted in,
	// as [Options.Steps] gives it.
	NVTXStep = "nvtx-step"
)

// StreamOrder is the check that device timestamps keep each stream's
// submission order.
//
// Kernels on one stream run in the order they were submitted, so none can
// start before a kernel submitted ahead of it on the same stream. The
// submission order is the correlation ID order: CUPTI assigns correlation
// IDs from one process-wide counter at API entry, before the launch is
// queued. A stream is a journal's (device, context, stream). Kernels that
// share a correlation ID, the nodes of one graph launch, are not ordered
// among themselves, and kernels with no correlation ID are not checked.
//
// An inversion is a kernel whose device start is earlier than that of a
// kernel submitted before it on its stream; its magnitude is the
// difference to the latest such start. An inversion crosses a boundary
// when a boundary the gate uses lies between the two starts: the device
// timestamps then put a kernel in a different iteration than the one its
// stream ran it in, and per-iteration counts are not evidence of anything.
// One that crosses no boundary moves nothing between iterations and is
// only recorded.
type StreamOrder struct {
	// Order is how submission order was determined: "correlation".
	Order string `json:"order"`

	Streams int `json:"streams"`
	Kernels int `json:"kernels"`

	// Inversions counts the kernels that started before an earlier
	// submission on their stream, on InvertedStreams streams, the worst by
	// WorstNanos.
	Inversions      int   `json:"inversions"`
	InvertedStreams int   `json:"inverted_streams"`
	WorstNanos      int64 `json:"worst_ns"`

	// Crossing counts the inversions that cross a boundary the gate uses,
	// the worst by WorstCrossingNanos.
	Crossing           int   `json:"crossing"`
	WorstCrossingNanos int64 `json:"worst_crossing_ns"`
}

// streamOrder checks the kernels of records against submission order.
// boundaries is sorted; an inversion whose two starts enclose one, ends
// included, crosses it.
func streamOrder(records timeline.Records, boundaries []int64) StreamOrder {
	type stream struct {
		journal                 string
		device, context, stream uint32
	}
	type launch struct {
		correlation uint32
		start       int64
	}
	streams := make(map[stream][]launch)
	for _, a := range records.Activities {
		if recordClass(a.Subtype) != classKernel || a.Correlation == 0 {
			continue
		}
		s := stream{a.Journal, a.Device, a.Context, a.Stream}
		streams[s] = append(streams[s], launch{a.Correlation, a.Start})
	}
	o := StreamOrder{Order: "correlation", Streams: len(streams)}
	crosses := func(from, to int64) bool {
		i := sort.Search(len(boundaries), func(i int) bool { return boundaries[i] >= from })
		return i < len(boundaries) && boundaries[i] <= to
	}
	for _, ls := range streams {
		o.Kernels += len(ls)
		sort.Slice(ls, func(i, j int) bool {
			if ls[i].correlation != ls[j].correlation {
				return ls[i].correlation < ls[j].correlation
			}
			return ls[i].start < ls[j].start
		})
		// Kernels of one ID sort by start, so latest, the latest start
		// so far, is never later than an ID's own kernel.
		latest := ls[0].start
		inverted := false
		for _, l := range ls {
			if l.start >= latest {
				latest = l.start
				continue
			}
			d := latest - l.start
			o.Inversions++
			inverted = true
			o.WorstNanos = max(o.WorstNanos, d)
			if crosses(l.start, latest) {
				o.Crossing++
				o.WorstCrossingNanos = max(o.WorstCrossingNanos, d)
			}
		}
		if inverted {
			o.InvertedStreams++
		}
	}
	return o
}

// String summarizes o.
func (o StreamOrder) String() string {
	return fmt.Sprintf("%d of %d kernels on %d of %d streams started before a kernel submitted ahead of them (worst %d ns); %d cross a boundary (worst %d ns)",
		o.Inversions, o.Kernels, o.InvertedStreams, o.Streams, o.WorstNanos, o.Crossing, o.WorstCrossingNanos)
}
