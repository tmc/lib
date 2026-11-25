package timeline

import (
	"bytes"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func TestDecodeHostSamples(t *testing.T) {
	var buf bytes.Buffer
	id := wire.Identity{Session: [16]byte{1}, Process: 100, Generation: 1}
	writeRec := func(seq uint64, kind uint16, ts uint64, payload string) {
		t.Helper()
		if err := wire.Write(&buf, wire.Record{
			Kind:      kind,
			Identity:  id,
			Sequence:  seq,
			Timestamp: ts,
			Payload:   []byte(payload),
		}, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}
	writeRec(1, wire.KindActivity, 1000, `{"kind":"activity","subtype":"graph_trace","valid":true,"start":1000,"end":2000,"device":0,"stream":7,"graph_id":1}`)
	writeRec(2, wire.KindHost, 2500, `{"kind":"host_sample","sample":0,"part":0,"wall":2500,"threads":[{"tid":101,"state":"S","utime_ticks":10,"stime_ticks":2,"minflt":50,"majflt":1,"cpu":4,"numa_node":1,"wchan":"futex_wait_queue","vol_ctxt":12,"nonvol_ctxt":3,"runq_wait_ns":45000}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`)
	writeRec(3, wire.KindFinalized, 3000, `{"state":"finalized","dropped":0}`)

	recs, err := Decode(map[string][]byte{"capture.journal": buf.Bytes()}, MaxRecords, 1<<20)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if len(recs.HostSamples) != 1 {
		t.Fatalf("HostSamples len = %d, want 1", len(recs.HostSamples))
	}
	hs := recs.HostSamples[0]
	if hs.Wall != 2500 || len(hs.Threads) != 1 {
		t.Fatalf("unexpected HostSample: %+v", hs)
	}
	th := hs.Threads[0]
	if th.TID != 101 || th.MinFlt != 50 || th.MajFlt != 1 || th.Wchan != "futex_wait_queue" {
		t.Fatalf("unexpected thread sample: %+v", th)
	}
	if th.CPU == nil || *th.CPU != 4 || th.NUMANode == nil || *th.NUMANode != 1 {
		t.Fatalf("unexpected cpu/numa: cpu=%v numa=%v", th.CPU, th.NUMANode)
	}
	if th.VolCtxt == nil || *th.VolCtxt != 12 || th.NonVolCtxt == nil || *th.NonVolCtxt != 3 || th.RunqWaitNanos == nil || *th.RunqWaitNanos != 45000 {
		t.Fatalf("unexpected ctxt/runq: %+v", th)
	}
}
