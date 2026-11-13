package cudaprof

import (
	"math/rand"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// on is one activity of journal "j" on a context and stream.
func on(context, stream uint32, start, end int64) timeline.Activity {
	return timeline.Activity{Journal: "j", Context: context, Stream: stream, Start: start, End: end}
}

func TestPartitions(t *testing.T) {
	type part struct {
		context            uint32
		streams            []uint32
		busy, idle, overlp int64
	}
	tests := []struct {
		name           string
		key            PartitionKey
		acts           []timeline.Activity
		aside          []timeline.Span
		span           int64
		union, concur  int64
		maxConcurrent  int
		parts          []part
		journalsDiffer bool
	}{
		{
			// Stream 1 runs [0,100) and [200,300), stream 2 [50,250). They
			// are busy together over [50,100) and [200,250).
			name:          "two streams with known overlap",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 1, 0, 100), on(1, 2, 50, 250), on(1, 1, 200, 300)},
			span:          300,
			union:         300,
			concur:        100,
			maxConcurrent: 2,
			parts: []part{
				{1, []uint32{1}, 200, 100, 100},
				{1, []uint32{2}, 200, 100, 100},
			},
		},
		{
			name:          "one stream overlaps nothing",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 7, 0, 10), on(1, 7, 5, 20), on(1, 7, 40, 50)},
			span:          50,
			union:         30,
			maxConcurrent: 1,
			parts:         []part{{1, []uint32{7}, 30, 20, 0}},
		},
		{
			name:          "touching across streams is not together",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 1, 0, 10), on(1, 2, 10, 20)},
			span:          20,
			union:         20,
			maxConcurrent: 1,
			parts: []part{
				{1, []uint32{1}, 10, 10, 0},
				{1, []uint32{2}, 10, 10, 0},
			},
		},
		{
			// [0,50) one, [50,60) two, [60,100) three, [100,120) two,
			// [120,150) one.
			name:          "three streams",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 1, 0, 100), on(1, 2, 50, 150), on(1, 3, 60, 120)},
			span:          150,
			union:         150,
			concur:        70,
			maxConcurrent: 3,
			parts: []part{
				{1, []uint32{1}, 100, 50, 50},
				{1, []uint32{2}, 100, 50, 70},
				{1, []uint32{3}, 60, 90, 60},
			},
		},
		{
			// Streams 1 and 2 share context 1 and merge; context 2 joins
			// it over [120,150).
			name:          "context merges its streams",
			key:           PartitionContext,
			acts:          []timeline.Activity{on(1, 1, 0, 100), on(1, 2, 50, 150), on(2, 3, 120, 200)},
			span:          200,
			union:         200,
			concur:        30,
			maxConcurrent: 2,
			parts: []part{
				{1, []uint32{1, 2}, 150, 50, 30},
				{2, []uint32{3}, 80, 120, 30},
			},
		},
		{
			// [15,25) is set aside: not in the window, as for the device.
			name:          "set aside leaves the window",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 1, 0, 10), on(1, 2, 30, 40)},
			aside:         []timeline.Span{{Start: 15, End: 25}},
			span:          30,
			union:         20,
			maxConcurrent: 1,
			parts: []part{
				{1, []uint32{1}, 10, 20, 0},
				{1, []uint32{2}, 10, 20, 0},
			},
		},
		{
			name:          "a record of no duration",
			key:           PartitionStream,
			acts:          []timeline.Activity{on(1, 1, 0, 10), on(1, 2, 5, 5)},
			span:          10,
			union:         10,
			maxConcurrent: 1,
			parts: []part{
				{1, []uint32{1}, 10, 0, 0},
				{1, []uint32{2}, 0, 10, 0},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := Partitions(tt.acts, tt.key, tt.aside)
			if err != nil {
				t.Fatal(err)
			}
			if p.Key != tt.key || p.Meaning == "" {
				t.Errorf("key %q meaning %q, want %q and a meaning", p.Key, p.Meaning, tt.key)
			}
			if p.SpanNanos != tt.span || p.UnionNanos != tt.union || p.ConcurrentNanos != tt.concur || p.MaxConcurrent != tt.maxConcurrent {
				t.Errorf("span %d union %d concurrent %d max %d; want %d %d %d %d", p.SpanNanos, p.UnionNanos, p.ConcurrentNanos, p.MaxConcurrent, tt.span, tt.union, tt.concur, tt.maxConcurrent)
			}
			if len(p.Partitions) != len(tt.parts) {
				t.Fatalf("partitions = %+v, want %d", p.Partitions, len(tt.parts))
			}
			for i, w := range tt.parts {
				g := p.Partitions[i]
				if g.Context != w.context || !reflect.DeepEqual(g.Streams, w.streams) || g.BusyNanos != w.busy || g.IdleNanos != w.idle || g.OverlapNanos != w.overlp {
					t.Errorf("partition %d = context %d streams %v busy %d idle %d overlap %d; want %d %v %d %d %d", i, g.Context, g.Streams, g.BusyNanos, g.IdleNanos, g.OverlapNanos, w.context, w.streams, w.busy, w.idle, w.overlp)
				}
			}
		})
	}
}

func TestPartitionsSeparateJournals(t *testing.T) {
	// The same context and stream ids in two process generations are two
	// partitions: CUPTI ids are only unique within a process.
	a := on(1, 1, 0, 100)
	b := on(1, 1, 50, 150)
	b.Journal = "k"
	p, err := Partitions([]timeline.Activity{a, b}, PartitionStream, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Partitions) != 2 || p.ConcurrentNanos != 50 {
		t.Errorf("partitions %d, concurrent %d; want 2, 50", len(p.Partitions), p.ConcurrentNanos)
	}
}

func TestPartitionsRefusesUnknownKey(t *testing.T) {
	if _, err := Partitions([]timeline.Activity{on(1, 1, 0, 1)}, "green-context", nil); err == nil {
		t.Error("unknown key accepted")
	}
	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": uniformJournal()}, obsjournaltest.CompleteStatus())
	if _, err := AnalyzeGaps(cap, GapOptions{MaxRecords: timeline.MaxRecords, Partition: "sm"}); err == nil {
		t.Error("Analyze accepted an unknown key")
	}
}

// TestPartitionsAgainstUnitCells checks the sweep against an independent
// oracle: random integer intervals, measured by counting the unit cells
// [t, t+1) each partition covers.
func TestPartitionsAgainstUnitCells(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for trial := 0; trial < 500; trial++ {
		streams := 1 + r.Intn(4)
		var acts []timeline.Activity
		for i := 0; i < 1+r.Intn(12); i++ {
			s := int64(r.Intn(100))
			acts = append(acts, on(1, uint32(r.Intn(streams)), s, s+int64(r.Intn(30))))
		}
		p, err := Partitions(acts, PartitionStream, nil)
		if err != nil {
			t.Fatal(err)
		}
		busy := make(map[uint32]map[int64]bool)
		for _, a := range acts {
			if busy[a.Stream] == nil {
				busy[a.Stream] = make(map[int64]bool)
			}
			for c := a.Start; c < a.End; c++ {
				busy[a.Stream][c] = true
			}
		}
		var union, concur int64
		overlap := make(map[uint32]int64)
		for c := int64(0); c < 200; c++ {
			var on []uint32
			for s, cells := range busy {
				if cells[c] {
					on = append(on, s)
				}
			}
			if len(on) > 0 {
				union++
			}
			if len(on) > 1 {
				concur++
				for _, s := range on {
					overlap[s]++
				}
			}
		}
		if p.UnionNanos != union || p.ConcurrentNanos != concur {
			t.Fatalf("trial %d: union %d concurrent %d, cells say %d %d (%+v)", trial, p.UnionNanos, p.ConcurrentNanos, union, concur, acts)
		}
		for _, g := range p.Partitions {
			s := g.Streams[0]
			if g.BusyNanos != int64(len(busy[s])) || g.OverlapNanos != overlap[s] || g.IdleNanos != p.SpanNanos-g.BusyNanos {
				t.Fatalf("trial %d stream %d: busy %d overlap %d idle %d, cells say %d %d (span %d)", trial, s, g.BusyNanos, g.OverlapNanos, g.IdleNanos, len(busy[s]), overlap[s], p.SpanNanos)
			}
		}
	}
}

// streamKernel appends a kernel on device 0 on a context and stream.
func streamKernel(b *obsjournaltest.Builder, context, stream uint32, start, end uint64, correlation uint32) {
	b.Append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"start": start, "end": end, "device": 0, "context": context, "stream": stream, "correlation": correlation,
	})
}

// TestAnalyzePartitionsReconcile checks that the partitions of a device add
// up to it: the union of partition busy time is the device's active time,
// over the same window, in both the whole run and the steady state, with an
// interval set aside.
func TestAnalyzePartitionsReconcile(t *testing.T) {
	b := obsjournaltest.New()
	streamKernel(b, 1, 13, 1_000, 3_000, 1)
	streamKernel(b, 1, 14, 2_000, 5_000, 2)
	streamKernel(b, 1, 13, 6_000, 7_000, 3)
	// Set aside below, with the time around it.
	streamKernel(b, 1, 14, 8_000, 8_500, 4)
	streamKernel(b, 1, 14, 10_000, 12_000, 5)
	streamKernel(b, 1, 13, 11_000, 11_500, 6)
	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	opts := GapOptions{WarmupMS: 0.0015, MaxRecords: timeline.MaxRecords, Partition: PartitionStream, SetAside: []timeline.Span{{Start: 7_900, End: 9_000}}}
	report, err := AnalyzeGaps(cap, opts)
	if err != nil {
		t.Fatal(err)
	}
	if report.SetAsideRecords != 1 {
		t.Fatalf("set aside %d records, want 1", report.SetAsideRecords)
	}
	d := report.Devices[0]
	for _, s := range []*GapStats{d.Overall, d.SteadyState} {
		if s == nil {
			t.Fatal("missing stats")
		}
		p := s.Partitions
		if p == nil {
			t.Fatalf("%s: no partitions", s.Label)
		}
		if p.UnionNanos != s.ActiveNanos || p.SpanNanos != s.SpanNanos {
			t.Errorf("%s: partition union %d span %d, device active %d span %d", s.Label, p.UnionNanos, p.SpanNanos, s.ActiveNanos, s.SpanNanos)
		}
		acts := 0
		for _, g := range p.Partitions {
			acts += g.Activities
			if g.BusyNanos+g.IdleNanos != s.SpanNanos {
				t.Errorf("%s: stream %v busy %d + idle %d != span %d", s.Label, g.Streams, g.BusyNanos, g.IdleNanos, s.SpanNanos)
			}
		}
		if acts != s.Activities {
			t.Errorf("%s: partitions hold %d activities, device %d", s.Label, acts, s.Activities)
		}
	}
	// Whole run: window [1000,12000) less [7900,9000) is 9900. Stream 13
	// busy [1000,3000) [6000,7000) [11000,11500) = 3500; stream 14
	// [2000,5000) [10000,12000) = 5000. Together [2000,3000) [11000,11500).
	o := d.Overall.Partitions
	want := []struct{ busy, idle, overlap int64 }{{3_500, 6_400, 1_500}, {5_000, 4_900, 1_500}}
	if len(o.Partitions) != 2 {
		t.Fatalf("partitions = %d, want 2", len(o.Partitions))
	}
	for i, w := range want {
		g := o.Partitions[i]
		if g.BusyNanos != w.busy || g.IdleNanos != w.idle || g.OverlapNanos != w.overlap {
			t.Errorf("stream %v: busy %d idle %d overlap %d; want %d %d %d", g.Streams, g.BusyNanos, g.IdleNanos, g.OverlapNanos, w.busy, w.idle, w.overlap)
		}
	}
	if o.ConcurrentNanos != 1_500 || o.UnionNanos != 7_000 {
		t.Errorf("concurrent %d union %d, want 1500 7000", o.ConcurrentNanos, o.UnionNanos)
	}

	// The control: without a key nothing is partitioned.
	opts.Partition = ""
	plain, err := AnalyzeGaps(cap, opts)
	if err != nil {
		t.Fatal(err)
	}
	if plain.Devices[0].Overall.Partitions != nil {
		t.Error("partitions reported with no key")
	}
}
