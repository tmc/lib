package nativecontrol_test

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func runMemcpy2Journal(t *testing.T, extraEnv []string, args ...string) ([]byte, capture) {
	t.Helper()
	bin := controlBinary(t)
	_, status, captures := runBuilt(t, bin, extraEnv, append([]string{"memcpy2"}, args...)...)
	if !status.Exited() || status.ExitStatus() != 0 {
		t.Fatalf("memcpy2 scenario exited with %v", status)
	}
	c := only(t, captures)
	if len(c.failures) != 0 {
		t.Fatalf("unexpected producer failures: %q", c.failures)
	}
	data, err := os.ReadFile(c.path)
	if err != nil {
		t.Fatalf("read capture.journal %s: %v", c.path, err)
	}
	return data, c
}

// TestMemcpy2P2PFlowsIntoTimelineAndEPAdvise verifies that
// CUPTI_ACTIVITY_KIND_MEMCPY2 (CUpti_ActivityMemcpyPtoP4) records emitted by
// cupti_agent.c carry src_device, dst_device, and bytes through the wire
// journal into timeline.Decode, timeline.Events, and advise.AnalyzeRanksWithOptions
// with EPSummary.BytesProvenance == advise.EPBytesMeasured.
func TestMemcpy2P2PFlowsIntoTimelineAndEPAdvise(t *testing.T) {
	const epKernel = "_ZN7deep_ep9intranode8dispatchILi32ELb0EEEvPiiPKvS4_Pfi"

	j0, c0 := runMemcpy2Journal(t, nil, "0", "0", "1", "2097152", epKernel)
	j1, c1 := runMemcpy2Journal(t, nil, "1", "1", "0", "1048576", epKernel)

	if !c0.capability.Memcpy2 || !c1.capability.Memcpy2 {
		t.Fatalf("capability.Memcpy2 = (%v, %v), want (true, true)", c0.capability.Memcpy2, c1.capability.Memcpy2)
	}

	cap0 := &cudaprof.Capture{Files: map[string][]byte{"capture.journal": j0}}
	cap1 := &cudaprof.Capture{Files: map[string][]byte{"capture.journal": j1}}

	// Verify timeline.Events preserves per-peer P2P metadata from the journal.
	streams0, _ := timeline.Events(cap0)
	if len(streams0) == 0 {
		t.Fatalf("timeline.Events(rank0) returned no streams")
	}
	var gotP2P bool
	for _, evs := range streams0 {
		for _, ev := range evs {
			if ev.Subtype == "memcpy" && cupti.ActivityMemcpyKind(ev.CopyKind) == cupti.ActivityMemcpyKindPtop {
				gotP2P = true
				if !ev.HasPeerDevices {
					t.Errorf("rank0 P2P memcpy HasPeerDevices = false, want true")
				}
				if ev.SrcDevice != 0 || ev.DstDevice != 1 {
					t.Errorf("rank0 P2P memcpy src=%d dst=%d, want 0->1", ev.SrcDevice, ev.DstDevice)
				}
				if ev.Bytes != 2097152 {
					t.Errorf("rank0 P2P memcpy bytes=%d, want 2097152", ev.Bytes)
				}
			}
		}
	}
	if !gotP2P {
		t.Fatalf("rank0 timeline.Events missing P2P memcpy event: %+v", streams0)
	}

	// Verify end-to-end flow into advise.AnalyzeRanksWithOptions -> EPSummary.
	report, err := advise.AnalyzeRanksWithOptions([]advise.Rank{
		{Name: "rank0", Capture: cap0},
		{Name: "rank1", Capture: cap1},
	}, advise.RankOptions{Alignment: advise.AlignClock})
	if err != nil {
		t.Fatalf("AnalyzeRanksWithOptions: %v", err)
	}
	if report.Ranks == nil || report.Ranks.EP == nil {
		t.Fatalf("expected report.Ranks.EP to be populated")
	}
	ep := report.Ranks.EP
	if ep.BytesProvenance != advise.EPBytesMeasured {
		t.Errorf("BytesProvenance = %q, want %q", ep.BytesProvenance, advise.EPBytesMeasured)
	}
	if len(ep.PeerBytes) != 2 {
		t.Fatalf("len(PeerBytes) = %d, want 2: %+v", len(ep.PeerBytes), ep.PeerBytes)
	}
	if ep.PeerBytes[0].SrcDevice != 0 || ep.PeerBytes[0].DstDevice != 1 || ep.PeerBytes[0].TotalBytes != 2097152 {
		t.Errorf("PeerBytes[0] = %+v, want 0->1 2097152", ep.PeerBytes[0])
	}
	if ep.PeerBytes[1].SrcDevice != 1 || ep.PeerBytes[1].DstDevice != 0 || ep.PeerBytes[1].TotalBytes != 1048576 {
		t.Errorf("PeerBytes[1] = %+v, want 1->0 1048576", ep.PeerBytes[1])
	}
}

// TestMemcpy2RefusalDegradesCleanly verifies that if CUPTI refuses to enable
// CUPTI_ACTIVITY_KIND_MEMCPY2 (e.g. single-GPU or older runtime), the producer
// records memcpy2=false in capability and still captures kernels without error.
func TestMemcpy2RefusalDegradesCleanly(t *testing.T) {
	j, c := runMemcpy2Journal(t, []string{"CUDAPROF_TEST_REFUSE_MEMCPY2=1"}, "0", "0", "1", "1048576", "regular_kernel")
	if c.capability.Memcpy2 {
		t.Errorf("capability.Memcpy2 = true, want false when MEMCPY2 is refused")
	}
	if !c.capability.Activity {
		t.Errorf("capability.Activity = false, want true")
	}
	recs, err := timeline.Decode(map[string][]byte{"capture.journal": j}, timeline.MaxRecords, 16<<20)
	if err != nil {
		t.Fatalf("timeline.Decode: %v", err)
	}
	if len(recs.Activities) != 1 || recs.Activities[0].Subtype != "kernel" {
		t.Fatalf("decoded %d activities (%+v), want 1 kernel", len(recs.Activities), recs.Activities)
	}
}
