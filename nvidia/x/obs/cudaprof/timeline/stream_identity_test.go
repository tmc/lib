package timeline

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func appendStreamKernel(b *obsjournaltest.Builder, name string, device, context, stream uint32, start, end uint64, corr uint32) *obsjournaltest.Builder {
	return b.Append(wire.KindActivity, map[string]any{
		"kind":        "activity",
		"subtype":     "kernel",
		"name":        name,
		"valid":       true,
		"device":      device,
		"context":     context,
		"stream":      stream,
		"start":       start,
		"end":         end,
		"correlation": corr,
	})
}

// TestMultiProcessSharedStreamID7 verifies that two processes both using
// stream ID 7 at overlapping timestamps stay completely isolated under
// StreamKey, with zero merging/overlap and exact per-stream idle gaps.
func TestMultiProcessSharedStreamID7(t *testing.T) {
	const (
		journalA = "worker-process-1001-1-capture.journal"
		journalB = "worker-process-1002-1-capture.journal"
		streamID = uint32(7)
	)

	// Process A on device 0 stream 7: [1000, 3000], gap 2000 ns, [5000, 7000].
	// Process B on device 0 stream 7: [2000, 6000] (overlaps A1, A's gap, and A2),
	// gap 3000 ns, [9000, 11000].
	bA := obsjournaltest.NewProcess(1001, 1)
	appendStreamKernel(bA, "tp_gemm_a1", 0, 1, streamID, 1_000, 3_000, 1)
	appendStreamKernel(bA, "tp_gemm_a2", 0, 1, streamID, 5_000, 7_000, 2)

	bB := obsjournaltest.NewProcess(1002, 1)
	appendStreamKernel(bB, "tp_gemm_b1", 0, 1, streamID, 2_000, 6_000, 1)
	appendStreamKernel(bB, "tp_gemm_b2", 0, 1, streamID, 9_000, 11_000, 2)

	cap := &obsprofcore.Capture{
		Files: map[string][]byte{
			journalA: bA.Finalize(),
			journalB: bB.Finalize(),
		},
	}

	// JournalEvents preserves Journal and Device on every event.
	jevs, opaque, err := JournalEvents(cap)
	if err != nil {
		t.Fatalf("JournalEvents: %v", err)
	}
	if opaque {
		t.Fatalf("opaque = true, want false")
	}
	if len(jevs) != 4 {
		t.Fatalf("JournalEvents returned %d events, want 4", len(jevs))
	}

	// EventsByStream keeps Process A stream 7 and Process B stream 7 separate.
	byKey, opaque := EventsByStream(cap)
	if opaque {
		t.Fatalf("EventsByStream opaque = true, want false")
	}
	if len(byKey) != 2 {
		t.Fatalf("EventsByStream returned %d stream keys, want 2: %v", len(byKey), byKey)
	}

	keyA := StreamKey{Journal: journalA, Device: 0, Stream: streamID}
	keyB := StreamKey{Journal: journalB, Device: 0, Stream: streamID}

	checkStream := func(key StreamKey, wantNames []string, wantGap uint64) {
		t.Helper()
		evs := byKey[key]
		if len(evs) != len(wantNames) {
			t.Fatalf("%s: got %d events, want %d", key, len(evs), len(wantNames))
		}
		slices.SortFunc(evs, func(a, b Event) int {
			if a.Start < b.Start {
				return -1
			}
			if a.Start > b.Start {
				return 1
			}
			return 0
		})
		for i, ev := range evs {
			if ev.Name != wantNames[i] {
				t.Errorf("%s[%d].Name = %q, want %q", key, i, ev.Name, wantNames[i])
			}
			if ev.StreamKey() != key {
				t.Errorf("%s[%d].StreamKey() = %v, want %v", key, i, ev.StreamKey(), key)
			}
			if i > 0 && ev.Start < evs[i-1].End {
				t.Errorf("%s: unexpected overlap between %s [%d,%d] and %s [%d,%d]",
					key, evs[i-1].Name, evs[i-1].Start, evs[i-1].End, ev.Name, ev.Start, ev.End)
			}
		}
		gotGap := evs[1].Start - evs[0].End
		if gotGap != wantGap {
			t.Errorf("%s: gap = %d ns, want %d ns", key, gotGap, wantGap)
		}
	}

	checkStream(keyA, []string{"tp_gemm_a1", "tp_gemm_a2"}, 2_000)
	checkStream(keyB, []string{"tp_gemm_b1", "tp_gemm_b2"}, 3_000)

	// Decode + GroupActivitiesByStream and CheckSingleProcess.
	journals, err := Journals(cap)
	if err != nil {
		t.Fatalf("Journals: %v", err)
	}
	records, err := Decode(journals, MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	byAct := GroupActivitiesByStream(records.Activities)
	if len(byAct) != 2 || len(byAct[keyA]) != 2 || len(byAct[keyB]) != 2 {
		t.Fatalf("GroupActivitiesByStream = %d keys (A=%d B=%d), want 2 keys (2 each)",
			len(byAct), len(byAct[keyA]), len(byAct[keyB]))
	}

	active := ActiveProcessJournals(records)
	if !slices.Equal(active, []string{journalA, journalB}) {
		t.Fatalf("ActiveProcessJournals = %v, want [%s %s]", active, journalA, journalB)
	}
	err = CheckSingleProcess(records, "gaps")
	if !errors.Is(err, ErrMultiProcess) {
		t.Fatalf("CheckSingleProcess err = %v, want ErrMultiProcess", err)
	}
	if !strings.Contains(err.Error(), "-per-process") {
		t.Errorf("CheckSingleProcess error %q should mention -per-process", err.Error())
	}
}

// TestCheckSingleProcessAllowsNoCUDALauncher verifies that a NoCUDA launcher
// journal alongside one active CUDA worker is not refused as multi-process.
func TestCheckSingleProcessAllowsNoCUDALauncher(t *testing.T) {
	launcher := obsjournaltest.NewWithCapability(map[string]any{
		"kind":               "capability",
		"device_active_note": true,
	}).Unfinalized()
	worker := obsjournaltest.NewProcess(2001, 1)
	appendStreamKernel(worker, "k", 0, 1, 7, 1_000, 2_000, 1)

	records, err := Decode(map[string][]byte{
		"worker-process-2000-1-capture.journal": launcher,
		"worker-process-2001-1-capture.journal": worker.Finalize(),
	}, MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if err := CheckSingleProcess(records, "gaps"); err != nil {
		t.Fatalf("CheckSingleProcess refused launcher+worker: %v", err)
	}
}

// TestMultiProcessContextDeviceSyncResolution verifies that two processes using
// the same process-local CUPTI context ID on different devices resolve their
// synchronization spans to their own devices.
func TestMultiProcessContextDeviceSyncResolution(t *testing.T) {
	bA := obsjournaltest.NewProcess(3001, 1)
	appendStreamKernel(bA, "k_dev0", 0, 1, 7, 1_000, 2_000, 1)
	bA.Sync(1, 2_000, 2_500, 1, 2)

	bB := obsjournaltest.NewProcess(3002, 1)
	appendStreamKernel(bB, "k_dev1", 1, 1, 7, 1_500, 2_500, 1)
	bB.Sync(1, 2_500, 3_500, 1, 2)

	records, err := Decode(map[string][]byte{
		"worker-process-3001-1-capture.journal": bA.Finalize(),
		"worker-process-3002-1-capture.journal": bB.Finalize(),
	}, MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if records.UnresolvedSyncs != 0 {
		t.Fatalf("UnresolvedSyncs = %d, want 0", records.UnresolvedSyncs)
	}
	if len(records.Syncs) != 2 {
		t.Fatalf("len(Syncs) = %d, want 2", len(records.Syncs))
	}
	byDev := map[uint32]int64{}
	for _, s := range records.Syncs {
		byDev[s.Device] += s.End - s.Start
	}
	if byDev[0] != 500 || byDev[1] != 1_000 {
		t.Errorf("sync nanos by device = %v, want map[0:500 1:1000]", byDev)
	}
}

func TestJournalEventsGraphIDsAreLocalToJournal(t *testing.T) {
	const nodeJournal = "worker-process-1001-1-capture.journal"
	const envelopeJournal = "worker-process-1002-1-capture.journal"
	nodes := obsjournaltest.NewProcess(1001, 1)
	nodes.Append(wire.KindActivity, map[string]any{
		"subtype": "kernel", "name": "kernel", "valid": true,
		"start": 1000, "end": 2000, "graph_id": 7, "graph_node_id": 1,
	})
	envelope := obsjournaltest.NewProcess(1002, 1)
	envelope.Append(wire.KindActivity, map[string]any{
		"subtype": "graph_trace", "valid": true,
		"start": 1000, "end": 2000, "graph_id": 7,
	})
	cap := &obsprofcore.Capture{Files: map[string][]byte{
		nodeJournal: nodes.Finalize(), envelopeJournal: envelope.Finalize(),
	}}
	events, opaque, err := JournalEvents(cap)
	if err != nil {
		t.Fatal(err)
	}
	if !opaque || len(events) != 2 || !slices.ContainsFunc(events, func(e Event) bool {
		return e.Journal == envelopeJournal && e.Subtype == "graph_trace"
	}) {
		t.Fatalf("JournalEvents = %+v, opaque %v, want node and opaque replay", events, opaque)
	}
}
