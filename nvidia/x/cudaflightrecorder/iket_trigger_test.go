package cudaflightrecorder_test

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func buildTestIKETDAG(t *testing.T) *iket.DAG {
	t.Helper()
	dag, err := iket.NewDAG("megakernel_pipe")
	if err != nil {
		t.Fatalf("NewDAG: %v", err)
	}
	if err := dag.AddEdge("train_Forward", "train_Backward", "grad", "phase_barrier"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}
	if err := dag.AddEdge("train_Backward", "serve_DecodeAttention", "w_bf16", "ld_volatile_bf16"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}
	return dag
}

func buildTestIKETTrace(t *testing.T, events []cudaprofile.Event) *iket.Trace {
	t.Helper()
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(events)},
		Events: events,
	}
	names := map[uint16]string{
		1: "train_Forward",
		2: "train_Backward",
		3: "serve_DecodeAttention",
	}
	it, err := iket.FromSpanTrace(tr, "megakernel_iket", [3]int{2, 1, 1}, [3]int{64, 1, 1}, names)
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	return it
}

func TestEvaluateIKETIncident(t *testing.T) {
	dag := buildTestIKETDAG(t)

	cleanEvents := []cudaprofile.Event{
		{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 1}, // train_Forward: 400 ns
		{Start: 1450, End: 1950, Block: 0, Warp: 0, ID: 2}, // train_Backward: 500 ns (gap +50)
		{Start: 2000, End: 2300, Block: 0, Warp: 0, ID: 3}, // serve_DecodeAttention: 300 ns (gap +50)
	}
	dagViolationEvents := []cudaprofile.Event{
		{Start: 1000, End: 1500, Block: 0, Warp: 0, ID: 1}, // train_Forward ends at 1500
		{Start: 1300, End: 1800, Block: 0, Warp: 0, ID: 2}, // train_Backward starts at 1300 (violation)
		{Start: 1900, End: 2200, Block: 0, Warp: 0, ID: 3},
	}

	t.Run("clean_trace_within_p99", func(t *testing.T) {
		trace := buildTestIKETTrace(t, cleanEvents)
		inc, err := cudaflightrecorder.EvaluateIKETIncident(trace, cudaflightrecorder.IKETTriggerPolicy{
			DAG: dag,
			MaxRegionP99Ns: map[string]uint64{
				"serve_DecodeAttention": 500,
				"train_Forward":         600,
			},
		})
		if err != nil {
			t.Fatalf("EvaluateIKETIncident: %v", err)
		}
		if inc.Triggered {
			t.Fatalf("Triggered = true (reason=%q), want false", inc.Reason)
		}
		if inc.Reason != "" {
			t.Errorf("Reason = %q, want empty", inc.Reason)
		}
		if len(inc.Regions) != 3 {
			t.Errorf("len(Regions) = %d, want 3", len(inc.Regions))
		}
		if len(inc.Edges) != 2 || len(inc.Violations) != 0 {
			t.Errorf("Edges=%d Violations=%d, want 2 and 0", len(inc.Edges), len(inc.Violations))
		}
	})

	t.Run("dag_violation_triggers", func(t *testing.T) {
		trace := buildTestIKETTrace(t, dagViolationEvents)
		inc, err := cudaflightrecorder.EvaluateIKETIncident(trace, cudaflightrecorder.IKETTriggerPolicy{
			DAG: dag,
			MaxRegionP99Ns: map[string]uint64{
				"serve_DecodeAttention": 100, // Also breached, but DAG check takes precedence.
			},
		})
		if err != nil {
			t.Fatalf("EvaluateIKETIncident: %v", err)
		}
		if !inc.Triggered {
			t.Fatal("Triggered = false, want true")
		}
		wantReason := "iket_dag_violation:train_Forward->train_Backward"
		if inc.Reason != wantReason {
			t.Errorf("Reason = %q, want %q", inc.Reason, wantReason)
		}
		if len(inc.Violations) != 1 {
			t.Errorf("len(Violations) = %d, want 1", len(inc.Violations))
		}
	})

	t.Run("p99_exceeded_triggers", func(t *testing.T) {
		trace := buildTestIKETTrace(t, cleanEvents)
		inc, err := cudaflightrecorder.EvaluateIKETIncident(trace, cudaflightrecorder.IKETTriggerPolicy{
			DAG: dag,
			MaxRegionP99Ns: map[string]uint64{
				"serve_DecodeAttention": 250, // actual is 300 ns
				"train_Forward":         600,
			},
		})
		if err != nil {
			t.Fatalf("EvaluateIKETIncident: %v", err)
		}
		if !inc.Triggered {
			t.Fatal("Triggered = false, want true")
		}
		wantReason := "iket_p99_exceeded:serve_DecodeAttention"
		if inc.Reason != wantReason {
			t.Errorf("Reason = %q, want %q", inc.Reason, wantReason)
		}
	})

	t.Run("validation_errors", func(t *testing.T) {
		if _, err := cudaflightrecorder.EvaluateIKETIncident(nil, cudaflightrecorder.IKETTriggerPolicy{}); err == nil {
			t.Error("nil trace accepted")
		}
		badTrace := &iket.Trace{StringTable: []string{""}}
		if _, err := cudaflightrecorder.EvaluateIKETIncident(badTrace, cudaflightrecorder.IKETTriggerPolicy{}); err == nil {
			t.Error("invalid trace accepted")
		}
		trace := buildTestIKETTrace(t, cleanEvents)
		badDAG := &iket.DAG{Name: ""}
		if _, err := cudaflightrecorder.EvaluateIKETIncident(trace, cudaflightrecorder.IKETTriggerPolicy{DAG: badDAG}); err == nil {
			t.Error("invalid DAG accepted")
		}
	})
}

func TestSnapshotOnIKETIncident(t *testing.T) {
	rec, err := cudaflightrecorder.New(cudaflightrecorder.Config{
		Window:   5 * time.Second,
		Capacity: 128,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := rec.Start(); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer rec.Stop()

	rec.Push(cudaflightrecorder.Record{
		TimestampNs:   time.Now().UnixNano(),
		KernelName:    "cudamega_partitioned_tri_worker_iket",
		CorrelationID: 77,
		DurationNs:    2500,
	})

	dag := buildTestIKETDAG(t)
	cleanTrace := buildTestIKETTrace(t, []cudaprofile.Event{
		{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 1},
		{Start: 1450, End: 1950, Block: 0, Warp: 0, ID: 2},
		{Start: 2000, End: 2300, Block: 0, Warp: 0, ID: 3},
	})
	violationTrace := buildTestIKETTrace(t, []cudaprofile.Event{
		{Start: 1000, End: 1500, Block: 0, Warp: 0, ID: 1},
		{Start: 1300, End: 1800, Block: 0, Warp: 0, ID: 2},
		{Start: 1900, End: 2200, Block: 0, Warp: 0, ID: 3},
	})

	t.Run("no_trigger_no_snapshot", func(t *testing.T) {
		var buf bytes.Buffer
		manifest, inc, err := rec.SnapshotOnIKETIncident(context.Background(), &buf, cleanTrace, cudaflightrecorder.IKETTriggerPolicy{
			DAG:            dag,
			MaxRegionP99Ns: map[string]uint64{"serve_DecodeAttention": 500},
		})
		if err != nil {
			t.Fatalf("SnapshotOnIKETIncident: %v", err)
		}
		if manifest != nil {
			t.Errorf("manifest = %+v, want nil when not triggered", manifest)
		}
		if inc == nil || inc.Triggered {
			t.Errorf("inc = %+v, want non-nil with Triggered=false", inc)
		}
		if buf.Len() != 0 {
			t.Errorf("buf.Len() = %d, want 0 when not triggered", buf.Len())
		}
	})

	t.Run("dag_violation_captures_bundle", func(t *testing.T) {
		var buf bytes.Buffer
		manifest, inc, err := rec.SnapshotOnIKETIncident(context.Background(), &buf, violationTrace, cudaflightrecorder.IKETTriggerPolicy{
			DAG: dag,
		})
		if err != nil {
			t.Fatalf("SnapshotOnIKETIncident: %v", err)
		}
		wantReason := "iket_dag_violation:train_Forward->train_Backward"
		if inc == nil || !inc.Triggered || inc.Reason != wantReason {
			t.Fatalf("inc = %+v, want Triggered=true Reason=%q", inc, wantReason)
		}
		if manifest == nil || manifest.Reason != wantReason {
			t.Fatalf("manifest = %+v, want Reason=%q", manifest, wantReason)
		}
		bundle, err := cudaflightrecorder.ReadBundle(&buf)
		if err != nil {
			t.Fatalf("ReadBundle: %v", err)
		}
		if bundle.Manifest.Reason != wantReason {
			t.Errorf("bundle.Manifest.Reason = %q, want %q", bundle.Manifest.Reason, wantReason)
		}
		if bundle.Manifest.GPURecords < 1 {
			t.Errorf("bundle.Manifest.GPURecords = %d, want >= 1", bundle.Manifest.GPURecords)
		}
	})

	t.Run("p99_breach_captures_bundle", func(t *testing.T) {
		var buf bytes.Buffer
		manifest, inc, err := rec.SnapshotOnIKETIncident(context.Background(), &buf, cleanTrace, cudaflightrecorder.IKETTriggerPolicy{
			DAG:            dag,
			MaxRegionP99Ns: map[string]uint64{"serve_DecodeAttention": 200},
		})
		if err != nil {
			t.Fatalf("SnapshotOnIKETIncident: %v", err)
		}
		wantReason := "iket_p99_exceeded:serve_DecodeAttention"
		if inc == nil || !inc.Triggered || inc.Reason != wantReason {
			t.Fatalf("inc = %+v, want Triggered=true Reason=%q", inc, wantReason)
		}
		if manifest == nil || manifest.Reason != wantReason {
			t.Fatalf("manifest = %+v, want Reason=%q", manifest, wantReason)
		}
		bundle, err := cudaflightrecorder.ReadBundle(&buf)
		if err != nil {
			t.Fatalf("ReadBundle: %v", err)
		}
		if bundle.Manifest.Reason != wantReason {
			t.Errorf("bundle.Manifest.Reason = %q, want %q", bundle.Manifest.Reason, wantReason)
		}
	})

	t.Run("nil_guards", func(t *testing.T) {
		var nilRec *cudaflightrecorder.Recorder
		var buf bytes.Buffer
		if _, _, err := nilRec.SnapshotOnIKETIncident(context.Background(), &buf, cleanTrace, cudaflightrecorder.IKETTriggerPolicy{}); err == nil || !strings.Contains(err.Error(), "nil recorder") {
			t.Errorf("nil recorder err = %v", err)
		}
		if _, _, err := rec.SnapshotOnIKETIncident(context.Background(), nil, cleanTrace, cudaflightrecorder.IKETTriggerPolicy{}); err == nil || !strings.Contains(err.Error(), "nil snapshot writer") {
			t.Errorf("nil writer err = %v", err)
		}
	})
}

func ExampleEvaluateIKETIncident() {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 1},
			{Start: 1500, End: 2100, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(tr, "megakernel_iket", [3]int{1, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
		1: "train_Forward",
		2: "serve_DecodeAttention",
	})
	if err != nil {
		log.Fatal(err)
	}

	dag, err := iket.NewDAG("megakernel_pipe")
	if err != nil {
		log.Fatal(err)
	}
	if err := dag.AddEdge("train_Forward", "serve_DecodeAttention", "w_bf16", "ld_volatile_bf16"); err != nil {
		log.Fatal(err)
	}

	inc, err := cudaflightrecorder.EvaluateIKETIncident(it, cudaflightrecorder.IKETTriggerPolicy{
		DAG:            dag,
		MaxRegionP99Ns: map[string]uint64{"serve_DecodeAttention": 500},
	})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("triggered=%t reason=%s violations=%d\n", inc.Triggered, inc.Reason, len(inc.Violations))

	// Output:
	// triggered=true reason=iket_p99_exceeded:serve_DecodeAttention violations=0
}
