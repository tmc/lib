package diag_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	diag "github.com/tmc/lib/nvidia/x/obs/diag"
	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func createTestFlightRingSnapshot(t *testing.T) *cudaflightrecorder.FlightRingSnapshot {
	t.Helper()
	cfg := iket.FlightConfig{
		RingPtr: 0x7f0010000000,
		Mode:    iket.FlightModeEntryExit,
		Mask:    0x00000001,
	}
	ring, err := iket.NewFlightRing(8, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}

	ring.Append(iket.FlightRecord{Clock: 1000, KernelID: 1, Flags: iket.FlightFlagEntry, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1100, KernelID: 2, Flags: iket.FlightFlagEntry, SMID: 1, CTAID: 2})
	ring.Append(iket.FlightRecord{Clock: 1450, KernelID: 1, Flags: iket.FlightFlagExit, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1600, KernelID: 2, Flags: iket.FlightFlagExit, SMID: 1, CTAID: 2})

	snap, err := cudaflightrecorder.DecodeFlightRing(ring, cudaflightrecorder.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{
			1: "gemm_kernel",
			2: "rmsnorm_kernel",
		},
		ClockToNs: func(clock uint64) int64 { return int64(clock * 2) },
	})
	if err != nil {
		t.Fatalf("DecodeFlightRing: %v", err)
	}
	return snap
}

func TestFlightRingSnapshotMinimalReproducerBundle(t *testing.T) {
	snap := createTestFlightRingSnapshot(t)

	bundle, err := diag.FlightRingMinimalReproducerBundle(snap, diag.ReproducerBundleOptions{
		Reason:                "test_deadlock_repro",
		IncludeGPUVisTimeline: true,
	})
	if err != nil {
		t.Fatalf("FlightRingMinimalReproducerBundle: %v", err)
	}

	if bundle == nil {
		t.Fatal("expected non-nil bundle")
	}

	if bundle.Manifest.Reason != "test_deadlock_repro" {
		t.Errorf("manifest reason = %q, want test_deadlock_repro", bundle.Manifest.Reason)
	}

	// Verify required files exist in bundle
	requiredFiles := []string{
		"flight_ring.json",
		"gpuvis_timeline.json",
		"reproducer_test.go",
		"go.mod",
	}
	for _, req := range requiredFiles {
		if _, ok := bundle.Files[req]; !ok {
			t.Errorf("bundle missing required file: %q", req)
		}
	}

	// Verify reproducer is valid
	repro, err := bundle.Reproducer()
	if err != nil {
		t.Fatalf("bundle.Reproducer(): %v", err)
	}
	if repro == nil || len(repro.Rows) == 0 {
		t.Errorf("expected non-empty reproducer rows")
	}

	// Verify GPUVis timeline in bundle is decodable
	timeline, err := bundle.GPUVisTimeline()
	if err != nil {
		t.Fatalf("bundle.GPUVisTimeline(): %v", err)
	}
	var spans []cudaflightrecorder.GPUVisEvent
	for _, ev := range timeline.TraceEvents {
		if ev.Ph == "X" {
			spans = append(spans, ev)
		}
	}
	if len(spans) != 2 {
		t.Errorf("len(spans) = %d, want 2", len(spans))
	}
}

func TestFlightRingSnapshotBuildMinimalBundle(t *testing.T) {
	snap := createTestFlightRingSnapshot(t)

	minBundle, err := diag.BuildFlightRingMinimalBundle(snap, diag.ReproducerBundleOptions{
		Reason: "direct_repro_test",
	})
	if err != nil {
		t.Fatalf("BuildFlightRingMinimalBundle: %v", err)
	}

	if minBundle == nil {
		t.Fatal("expected non-nil MinimalBundle")
	}

	if len(minBundle.Files) == 0 {
		t.Fatal("expected non-empty files in MinimalBundle")
	}

	if _, ok := minBundle.Files["reproducer_test.go"]; !ok {
		t.Errorf("expected reproducer_test.go in MinimalBundle")
	}
}

func TestEscalateFlightRingSnapshot(t *testing.T) {
	snap := createTestFlightRingSnapshot(t)
	baseDir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatalf("EvalSymlinks: %v", err)
	}
	outDir := filepath.Join(baseDir, "fltqual_pkg")

	res, err := diag.EscalateFlightRingSnapshot(context.Background(), snap, diag.EscalateOptions{
		OutputDir:   outDir,
		PackageName: "fltqual",
		TestName:    "TestFlightRingReproducer",
	})
	if err != nil {
		t.Fatalf("EscalateFlightRingSnapshot: %v", err)
	}

	if res.PackageName != "fltqual" {
		t.Errorf("res.PackageName = %q, want fltqual", res.PackageName)
	}

	// Verify on-disk files
	for _, name := range []string{"reproducer_test.go", "go.mod", "testdata/candidate.ptx", "testdata/source.ptx"} {
		path := filepath.Join(outDir, name)
		if _, err := os.Stat(path); err != nil {
			t.Errorf("file %q not found in output directory: %v", name, err)
		}
	}
}
