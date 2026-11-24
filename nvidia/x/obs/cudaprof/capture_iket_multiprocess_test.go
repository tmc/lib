package cudaprof_test

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

func buildAllReduceIKETJSON(t *testing.T, pid, gen uint64, dev int, spinNs, copyNs uint64) []byte {
	t.Helper()
	tr := &iket.RingTrace{
		Events: []iket.Event{
			{Start: 10_000, End: 10_000 + spinNs, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 10_000 + spinNs + 100, End: 10_000 + spinNs + 100 + copyNs, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	names := map[uint16]string{
		1: "all_reduce_spin",
		2: "all_reduce_copy",
	}
	it, err := iket.FromSpanTrace(tr, "custom_all_reduce", [3]int{4, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	devCopy := dev
	it.XLib = &iket.LibExt{
		PID:        pid,
		Generation: gen,
		DeviceID:   &devCopy,
	}
	var buf bytes.Buffer
	if err := it.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	return buf.Bytes()
}

func buildSyntheticRingBuffer(t *testing.T, events []ring.Event, extraDrops uint64) []byte {
	t.Helper()
	cfg := ring.Config{Rings: 2, Capacity: 2}
	buf, err := ring.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("ring.NewBuffer: %v", err)
	}
	const (
		headerSize  = 32
		counterSize = 8
		seal        = 0x4c414553
	)
	le := binary.LittleEndian
	counts := make([]uint64, cfg.Rings)
	eventsOff := headerSize + counterSize*cfg.Rings
	for _, ev := range events {
		r := int(ev.SM % uint32(cfg.Rings))
		idx := counts[r]
		counts[r]++
		if idx < uint64(cfg.Capacity) {
			off := eventsOff + (r*cfg.Capacity+int(idx))*ring.EventSize
			le.PutUint64(buf[off+0:], ev.Start)
			le.PutUint64(buf[off+8:], ev.End)
			le.PutUint32(buf[off+16:], ev.SM)
			le.PutUint32(buf[off+20:], ev.Block)
			le.PutUint16(buf[off+24:], ev.ID)
			le.PutUint16(buf[off+26:], ev.Warp)
			le.PutUint32(buf[off+28:], seal)
		}
	}
	counts[0] += extraDrops
	for r, c := range counts {
		le.PutUint64(buf[headerSize+counterSize*r:], c)
	}
	return buf
}

func TestParseIKETAttribution(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want cudaprof.IKETAttribution
	}{
		{
			name: "full_dashed_member",
			in:   "iket-pid-1001-gen-2-dev-3-all_reduce.iket.json",
			want: cudaprof.IKETAttribution{PID: 1001, Generation: 2, DeviceID: 3},
		},
		{
			name: "process_dir_and_dev_file",
			in:   "process-2048-1/dev0-all_reduce.iket.ring",
			want: cudaprof.IKETAttribution{PID: 2048, Generation: 1, DeviceID: 0},
		},
		{
			name: "underscored_tokens",
			in:   "iket_pid_55_gen_4_device_7.trace.json",
			want: cudaprof.IKETAttribution{PID: 55, Generation: 4, DeviceID: 7},
		},
		{
			name: "no_attribution",
			in:   "all_reduce.iket.json",
			want: cudaprof.IKETAttribution{PID: 0, Generation: 0, DeviceID: -1},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := cudaprof.ParseIKETAttribution(tc.in)
			if got != tc.want {
				t.Errorf("ParseIKETAttribution(%q) = %+v, want %+v", tc.in, got, tc.want)
			}
		})
	}
}

func TestReadCaptureIKETTraces_MultiProcessTPWorkers(t *testing.T) {
	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"iket-pid-2001-gen-1-dev-0-all_reduce.iket.json": buildAllReduceIKETJSON(t, 2001, 1, 0, 5000, 1200),
			"iket-pid-2002-gen-1-dev-1-all_reduce.iket.json": buildAllReduceIKETJSON(t, 2002, 1, 1, 8000, 1300),
			"iket-pid-2002-gen-2-dev-1-all_reduce.iket.json": buildAllReduceIKETJSON(t, 2002, 2, 1, 2000, 1400),
			"iket-pid-2003-gen-1-dev-2-all_reduce.iket.ring": buildSyntheticRingBuffer(t, []ring.Event{
				{Start: 1000, End: 4500, SM: 0, Block: 0, Warp: 0, ID: 1},
				{Start: 4600, End: 5800, SM: 0, Block: 0, Warp: 0, ID: 2},
			}, 3),
			"all_reduce.iket_dag.json": []byte(`{"name":"ignored_dag"}`),
			"capture-status.json":      []byte(`{"ok":true}`),
		},
	}

	workers, err := cudaprof.ReadCaptureIKETTraces(cap)
	if err != nil {
		t.Fatalf("ReadCaptureIKETTraces: %v", err)
	}
	if len(workers) != 4 {
		t.Fatalf("len(workers) = %d, want 4", len(workers))
	}

	wantAttrs := []cudaprof.IKETAttribution{
		{PID: 2001, Generation: 1, DeviceID: 0},
		{PID: 2002, Generation: 1, DeviceID: 1},
		{PID: 2002, Generation: 2, DeviceID: 1},
		{PID: 2003, Generation: 1, DeviceID: 2},
	}
	for i, want := range wantAttrs {
		if workers[i].Attribution != want {
			t.Errorf("workers[%d].Attribution = %+v, want %+v", i, workers[i].Attribution, want)
		}
	}
	if workers[3].RingTrace == nil {
		t.Fatal("workers[3].RingTrace is nil for binary ring buffer")
	}
	if workers[3].Dropped != 3 {
		t.Errorf("workers[3].Dropped = %d, want 3", workers[3].Dropped)
	}

	sums, err := cudaprof.SummarizeMultiProcessIKET(cap)
	if err != nil {
		t.Fatalf("SummarizeMultiProcessIKET: %v", err)
	}
	if len(sums) != 4 {
		t.Fatalf("len(sums) = %d, want 4", len(sums))
	}

	// Verify spin vs copy region totals stayed isolated per worker.
	wantSpin := []uint64{5000, 8000, 2000}
	wantCopy := []uint64{1200, 1300, 1400}
	for i := range 3 {
		byName := make(map[string]uint64, len(sums[i].Regions))
		for _, r := range sums[i].Regions {
			byName[r.Name] = r.TotalDurNs
		}
		if byName["all_reduce_spin"] != wantSpin[i] {
			t.Errorf("worker %d spin = %d, want %d", i, byName["all_reduce_spin"], wantSpin[i])
		}
		if byName["all_reduce_copy"] != wantCopy[i] {
			t.Errorf("worker %d copy = %d, want %d", i, byName["all_reduce_copy"], wantCopy[i])
		}
	}
}

func TestReadCaptureIKETTraces_MalformedFailsClosed(t *testing.T) {
	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"iket-pid-3001-gen-1-dev-0.iket.json": []byte(`{not valid json`),
		},
	}
	_, err := cudaprof.ReadCaptureIKETTraces(cap)
	if err == nil {
		t.Fatal("expected error for malformed IKET trace, got nil")
	}
	if !strings.Contains(err.Error(), "iket-pid-3001-gen-1-dev-0.iket.json") {
		t.Errorf("error %q does not name offending member", err.Error())
	}
}

func ExampleSummarizeMultiProcessIKET() {
	makeTrace := func(pid, gen uint64, dev int, spinNs, copyNs uint64) []byte {
		tr := &iket.RingTrace{
			Events: []iket.Event{
				{Start: 1000, End: 1000 + spinNs, SM: 0, Block: 0, Warp: 0, ID: 1},
				{Start: 1000 + spinNs, End: 1000 + spinNs + copyNs, SM: 0, Block: 0, Warp: 0, ID: 2},
			},
		}
		it, err := iket.FromSpanTrace(tr, "all_reduce", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "spin", 2: "copy"})
		if err != nil {
			panic(err)
		}
		var buf bytes.Buffer
		if err := it.WriteJSON(&buf); err != nil {
			panic(err)
		}
		return buf.Bytes()
	}

	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"iket-pid-101-gen-1-dev-0-all_reduce.iket.json": makeTrace(101, 1, 0, 4000, 1000),
			"iket-pid-102-gen-1-dev-1-all_reduce.iket.json": makeTrace(102, 1, 1, 7000, 1000),
		},
	}
	sums, err := cudaprof.SummarizeMultiProcessIKET(cap)
	if err != nil {
		panic(err)
	}
	for _, s := range sums {
		fmt.Printf("pid=%d gen=%d dev=%d regions=%d\n", s.Attribution.PID, s.Attribution.Generation, s.Attribution.DeviceID, len(s.Regions))
	}
	// Output:
	// pid=101 gen=1 dev=0 regions=2
	// pid=102 gen=1 dev=1 regions=2
}
