package advise

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func intPtr(v int) *int          { return &v }
func u64Ptr(v uint64) *uint64    { return &v }

func TestAnalyzeInterGraphGapBreakdown(t *testing.T) {
	// 5 graph replays, each 1.0 ms (1_000_000 ns), separated by 4 gaps:
	// gap 0: [2_000_000, 4_000_000] = 2.0 ms -> page_faults (majflt +2, minflt +300)
	// gap 1: [5_000_000, 8_000_000] = 3.0 ms -> futex_epoll_wakeups (wchan=futex_wait_queue, vol_ctxt +40)
	// gap 2: [9_000_000, 10_500_000] = 1.5 ms -> numa (cpu 2 -> 66, numa_node 0 -> 1)
	// gap 3: [11_500_000, 12_500_000] = 1.0 ms -> unattributed (no host sample in gap)
	// Total span: 1_000_000 .. 13_500_000 = 12.5 ms.
	// Total gap: 7.5 ms (60.0% of span). Mean = 1875 us, max = 3000 us.
	graphs := []timeline.Activity{
		{Device: 0, Stream: 7, GraphID: 1, Start: 1_000_000, End: 2_000_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 4_000_000, End: 5_000_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 8_000_000, End: 9_000_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 10_500_000, End: 11_500_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 12_500_000, End: 13_500_000, Subtype: "graph_trace"},
	}

	samples := []timeline.HostSample{
		// Baseline before gap 0
		{
			Sample: 0, Wall: 1_500_000, Last: true,
			Threads: []timeline.HostThreadSample{{
				TID: 100, State: "R", MinFlt: 100, MajFlt: 0, CPU: intPtr(2), NUMANode: intPtr(0),
				VolCtxt: u64Ptr(10), NonVolCtxt: u64Ptr(1), RunqWaitNanos: u64Ptr(0),
			}},
		},
		// Inside gap 0: page faults
		{
			Sample: 1, Wall: 3_000_000, Last: true,
			Threads: []timeline.HostThreadSample{{
				TID: 100, State: "D", MinFlt: 400, MajFlt: 2, CPU: intPtr(2), NUMANode: intPtr(0),
				VolCtxt: u64Ptr(10), NonVolCtxt: u64Ptr(1), RunqWaitNanos: u64Ptr(0),
			}},
		},
		// Inside gap 1: futex/epoll wakeup
		{
			Sample: 2, Wall: 6_500_000, Last: true,
			Threads: []timeline.HostThreadSample{{
				TID: 100, State: "S", MinFlt: 400, MajFlt: 2, CPU: intPtr(2), NUMANode: intPtr(0),
				Wchan: "futex_wait_queue", VolCtxt: u64Ptr(50), NonVolCtxt: u64Ptr(1), RunqWaitNanos: u64Ptr(0),
			}},
		},
		// Inside gap 2: NUMA migration
		{
			Sample: 3, Wall: 9_800_000, Last: true,
			Threads: []timeline.HostThreadSample{{
				TID: 100, State: "R", MinFlt: 400, MajFlt: 2, CPU: intPtr(66), NUMANode: intPtr(1),
				VolCtxt: u64Ptr(50), NonVolCtxt: u64Ptr(1), RunqWaitNanos: u64Ptr(0),
			}},
		},
		// No sample inside gap 3 [11_500_000, 12_500_000] -> unattributed!
	}

	summary := AnalyzeInterGraphGap(graphs, nil, samples)
	if summary == nil {
		t.Fatal("AnalyzeInterGraphGap returned nil, want populated summary")
	}
	if summary.MeasuredGapNegligible {
		t.Fatal("MeasuredGapNegligible = true, want false")
	}
	if summary.ReplayCount != 5 || summary.GapCount != 4 {
		t.Fatalf("replays=%d gaps=%d, want 5 and 4", summary.ReplayCount, summary.GapCount)
	}
	if summary.TotalGapNanos != 7_500_000 {
		t.Fatalf("TotalGapNanos = %d, want 7500000", summary.TotalGapNanos)
	}
	if math.Abs(summary.MeanGapUs-1875.0) > 0.01 {
		t.Errorf("MeanGapUs = %.2f, want 1875.0", summary.MeanGapUs)
	}
	if math.Abs(summary.MaxGapUs-3000.0) > 0.01 {
		t.Errorf("MaxGapUs = %.2f, want 3000.0", summary.MaxGapUs)
	}
	if math.Abs(summary.GapSharePct-60.0) > 0.01 {
		t.Errorf("GapSharePct = %.2f, want 60.0", summary.GapSharePct)
	}

	byKind := make(map[InterGraphGapCauseKind]InterGraphGapCause)
	var sumNs int64
	for _, c := range summary.Causes {
		byKind[c.Kind] = c
		sumNs += c.AttributedNanos
	}
	if sumNs != summary.TotalGapNanos {
		t.Fatalf("sum of attributed causes = %d ns, want exact TotalGapNanos %d ns", sumNs, summary.TotalGapNanos)
	}
	if got := byKind[InterGraphCausePageFaults].AttributedNanos; got != 2_000_000 {
		t.Errorf("page_faults = %d ns, want 2000000", got)
	}
	if got := byKind[InterGraphCauseFutexEpoll].AttributedNanos; got != 3_000_000 {
		t.Errorf("futex_epoll_wakeups = %d ns, want 3000000", got)
	}
	if got := byKind[InterGraphCauseNUMA].AttributedNanos; got != 1_500_000 {
		t.Errorf("numa = %d ns, want 1500000", got)
	}
	if got := byKind[InterGraphCauseUnattributed].AttributedNanos; got != 1_000_000 {
		t.Errorf("unattributed = %d ns, want 1000000", got)
	}
	if summary.MajorFaults != 2 || summary.MinorFaults != 300 {
		t.Errorf("faults = (maj=%d, min=%d), want (2, 300)", summary.MajorFaults, summary.MinorFaults)
	}
	if summary.NUMAMigrations != 1 {
		t.Errorf("NUMAMigrations = %d, want 1", summary.NUMAMigrations)
	}
	if summary.VoluntaryCtxtSwitches != 40 {
		t.Errorf("VoluntaryCtxtSwitches = %d, want 40", summary.VoluntaryCtxtSwitches)
	}
}

func TestAnalyzeInterGraphGapNegligibleNoAlarm(t *testing.T) {
	// Tight back-to-back graph replays: 10 ms each, 10 us gaps (total 20 us < 0.5 ms, 0.07% of span).
	graphs := []timeline.Activity{
		{Device: 0, Stream: 7, GraphID: 1, Start: 1_000_000, End: 11_000_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 11_010_000, End: 21_010_000, Subtype: "graph_trace"},
		{Device: 0, Stream: 7, GraphID: 1, Start: 21_020_000, End: 31_020_000, Subtype: "graph_trace"},
	}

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
	for _, g := range graphs {
		raw, _ := json.Marshal(map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"start": g.Start, "end": g.End, "device": g.Device, "stream": g.Stream, "graph_id": g.GraphID,
		})
		writeRec(wire.KindActivity, uint64(g.Start), raw)
	}
	writeRec(wire.KindFinalized, 32_000_000, []byte(`{"state":"finalized","dropped":0}`))

	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"capture.journal": buf.Bytes()},
	}
	rep := &Report{}
	auditInterGraphGap(cap, rep)
	if rep.InterGraphGap == nil {
		t.Fatal("expected measured InterGraphGap summary even when negligible")
	}
	if !rep.InterGraphGap.MeasuredGapNegligible {
		t.Errorf("MeasuredGapNegligible = false, want true")
	}
	if len(rep.InterGraphGap.Causes) != 0 {
		t.Errorf("negligible gap should not invent host causes, got %+v", rep.InterGraphGap.Causes)
	}
	for _, item := range rep.Items {
		if item.Rule == "inter-graph-host-gap" {
			t.Errorf("negligible gap emitted spurious inter-graph-host-gap finding: %+v", item)
		}
	}
}

func TestAuditInterGraphGapEmitsRuleAndMarkdown(t *testing.T) {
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
	// Host samples: baseline + epoll wakeup in gap 0 + runq preemption in gap 1
	hs0 := `{"kind":"host_sample","sample":0,"part":0,"wall":1500000,"threads":[{"tid":42,"state":"R","utime_ticks":1,"stime_ticks":0,"minflt":10,"majflt":0,"cpu":0,"vol_ctxt":5,"nonvol_ctxt":1,"runq_wait_ns":0}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`
	hs1 := `{"kind":"host_sample","sample":1,"part":0,"wall":3500000,"threads":[{"tid":42,"state":"S","utime_ticks":1,"stime_ticks":0,"minflt":10,"majflt":0,"cpu":0,"wchan":"do_epoll_wait","vol_ctxt":25,"nonvol_ctxt":1,"runq_wait_ns":0}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`
	hs2 := `{"kind":"host_sample","sample":2,"part":0,"wall":7500000,"threads":[{"tid":42,"state":"R","utime_ticks":2,"stime_ticks":1,"minflt":10,"majflt":0,"cpu":0,"vol_ctxt":25,"nonvol_ctxt":9,"runq_wait_ns":1200000}],"last":true,"in_part":1,"threads_total":1,"unreadable":0,"overflowed":0}`
	for _, hs := range []struct {
		ts  uint64
		raw string
	}{{1_500_000, hs0}, {3_500_000, hs1}, {7_500_000, hs2}} {
		writeRec(wire.KindHost, hs.ts, []byte(hs.raw))
	}
	writeRec(wire.KindFinalized, 11_000_000, []byte(`{"state":"finalized","dropped":0}`))

	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"capture.journal": buf.Bytes()},
	}
	rep := &Report{}
	auditInterGraphGap(cap, rep)
	if rep.InterGraphGap == nil {
		t.Fatal("InterGraphGap is nil")
	}
	found := false
	for _, item := range rep.Items {
		if item.Rule == "inter-graph-host-gap" {
			found = true
			if item.HostTimeNanos != 6_000_000 {
				t.Errorf("HostTimeNanos = %d, want 6000000", item.HostTimeNanos)
			}
		}
	}
	if !found {
		t.Fatalf("expected inter-graph-host-gap item, got %+v", rep.Items)
	}
	md := rep.Markdown()
	if !strings.Contains(md, "Inter-Graph Host Gap") || !strings.Contains(md, "futex_epoll_wakeups") || !strings.Contains(md, "runq_preempt") {
		t.Errorf("Markdown missing inter-graph gap breakdown:\n%s", md)
	}
}
