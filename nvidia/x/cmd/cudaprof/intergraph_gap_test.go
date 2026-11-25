package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestShareReportInterGraphGapSection(t *testing.T) {
	var buf bytes.Buffer
	id := wire.Identity{Session: [16]byte{1}, Process: 100, Generation: 1}
	var seq uint64
	writeRec := func(kind uint16, ts uint64, payload []byte) {
		seq++
		if err := wire.Write(&buf, wire.Record{
			Kind:      kind,
			Identity:  id,
			Sequence:  seq,
			Timestamp: ts,
			Payload:   payload,
		}, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}

	replays := [][2]uint64{
		{1_000_000, 2_000_000},
		{5_000_000, 6_000_000},
		{9_000_000, 10_000_000},
	}
	for _, rp := range replays {
		raw, _ := json.Marshal(map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"start": rp[0], "end": rp[1], "device": 0, "stream": 7, "graph_id": 1,
		})
		writeRec(wire.KindActivity, rp[0], raw)
	}
	writeRec(wire.KindActivity, 1_100_000, []byte(`{"kind":"activity","subtype":"kernel","name":"decode_kernel","valid":true,"start":1100000,"end":1900000,"device":0,"stream":7,"graph_id":1}`))
	writeRec(wire.KindHost, 1_500_000, []byte(`{"kind":"host_sample","sample":0,"part":0,"wall":1500000,"threads":[{"tid":42,"state":"R","utime_ticks":1,"stime_ticks":0,"minflt":10,"majflt":0,"cpu":0,"vol_ctxt":5,"nonvol_ctxt":1}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`))
	writeRec(wire.KindHost, 3_500_000, []byte(`{"kind":"host_sample","sample":1,"part":0,"wall":3500000,"threads":[{"tid":42,"state":"S","utime_ticks":1,"stime_ticks":0,"minflt":150,"majflt":1,"cpu":0,"wchan":"futex_wait_queue","vol_ctxt":20,"nonvol_ctxt":1}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`))
	writeRec(wire.KindFinalized, 11_000_000, []byte(`{"state":"finalized","dropped":0}`))

	cap := &cudaprof.Capture{
		Files: map[string][]byte{"capture.journal": buf.Bytes()},
	}
	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "rank0", Capture: cap}},
	})
	if err != nil {
		t.Fatalf("buildShareReport: %v", err)
	}
	if rep.InterGraphGap == nil {
		t.Fatal("rep.InterGraphGap is nil")
	}
	var out bytes.Buffer
	if err := writeShareReportHTML(&out, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := out.String()
	if !strings.Contains(html, "section-intergraph-gap") || !strings.Contains(html, "page_faults") {
		t.Errorf("share report HTML missing inter-graph gap section:\n%s", html)
	}
}
