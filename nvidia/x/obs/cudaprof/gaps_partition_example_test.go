package cudaprof_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func ExamplePartitions() {
	// Stream 1 runs [0,100) and [200,300) ns; stream 2 runs [50,250) ns.
	acts := []timeline.Activity{
		{Context: 1, Stream: 1, Start: 0, End: 100},
		{Context: 1, Stream: 2, Start: 50, End: 250},
		{Context: 1, Stream: 1, Start: 200, End: 300},
	}
	p, err := cudaprof.Partitions(acts, cudaprof.PartitionStream, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, s := range p.Partitions {
		fmt.Printf("stream %d: busy %d idle %d overlapped %d\n", s.Streams[0], s.BusyNanos, s.IdleNanos, s.OverlapNanos)
	}
	fmt.Printf("union %d, 2 or more busy %d, of span %d\n", p.UnionNanos, p.ConcurrentNanos, p.SpanNanos)
	// Output:
	// stream 1: busy 200 idle 100 overlapped 100
	// stream 2: busy 200 idle 100 overlapped 100
	// union 300, 2 or more busy 100, of span 300
}
