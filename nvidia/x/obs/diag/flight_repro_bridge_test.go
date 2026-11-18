package diag_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	diag "github.com/tmc/lib/nvidia/x/obs/diag"
	iket "github.com/tmc/lib/nvidia/x/obs/iket"
)

func canonicalTempDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return dir
}

func compileStandaloneTest(t *testing.T, dir string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	cmd := exec.CommandContext(ctx, "go", "test", "-c")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOWORK=off")
	if cache := os.Getenv("GOCACHE"); cache != "" {
		cmd.Env = append(cmd.Env, "GOCACHE="+cache)
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go test -c in %s failed: %v\nOutput:\n%s", dir, err, string(out))
	}

	// Verify that the compiled test binary exists
	binPath := filepath.Join(dir, filepath.Base(dir)+".test")
	if _, err := os.Stat(binPath); err != nil {
		// On some platforms or configurations, binary may be named reproducer.test
		altPath := filepath.Join(dir, "reproducer.test")
		if _, errAlt := os.Stat(altPath); errAlt != nil {
			t.Fatalf("compiled test binary not found at %s or %s: %v", binPath, altPath, err)
		}
	}
}

func TestValidateReproducerManifest_LaunchGeometry(t *testing.T) {
	base := func() *diag.ReproducerManifest {
		return &diag.ReproducerManifest{
			Source: diag.DefaultReproducerPTX,
			Inputs: []uint64{1, 2},
			Shape:  []uint64{1, 1, 32},
			Grid:   [3]uint32{1, 1, 1},
			Block:  [3]uint32{32, 1, 1},
		}
	}

	if err := diag.ValidateReproducerManifest(base()); err != nil {
		t.Fatalf("base manifest should be valid, got: %v", err)
	}

	// Zero grid extent
	for i := 0; i < 3; i++ {
		m := base()
		m.Grid[i] = 0
		if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidLaunchGeometry) {
			t.Errorf("grid[%d]=0 should return ErrInvalidLaunchGeometry, got: %v", i, err)
		}
	}

	// Zero block extent
	for i := 0; i < 3; i++ {
		m := base()
		m.Block[i] = 0
		if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidLaunchGeometry) {
			t.Errorf("block[%d]=0 should return ErrInvalidLaunchGeometry, got: %v", i, err)
		}
	}

	// Excessive block threads (> 1024)
	m := base()
	m.Block = [3]uint32{1024, 2, 1}
	if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidLaunchGeometry) {
		t.Errorf("block threads 2048 should return ErrInvalidLaunchGeometry, got: %v", err)
	}
}

func TestValidateReproducerManifest_TensorShapes(t *testing.T) {
	m := &diag.ReproducerManifest{
		Source: diag.DefaultReproducerPTX,
		Inputs: []uint64{1},
		Shape:  []uint64{1, 0, 32},
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{32, 1, 1},
	}
	if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidTensorShape) {
		t.Fatalf("zero shape extent should return ErrInvalidTensorShape, got: %v", err)
	}
}

func TestValidateReproducerManifest_InputLengths(t *testing.T) {
	m := &diag.ReproducerManifest{
		Source: diag.DefaultReproducerPTX,
		Inputs: nil,
		Shape:  []uint64{1, 1, 32},
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{32, 1, 1},
	}
	if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidInputLengths) {
		t.Fatalf("empty inputs and nil reproducer should return ErrInvalidInputLengths, got: %v", err)
	}
}

func TestValidateReproducerManifest_EmptySource(t *testing.T) {
	m := &diag.ReproducerManifest{
		Source: "",
		Inputs: []uint64{1},
		Shape:  []uint64{1, 1, 32},
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{32, 1, 1},
	}
	if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidManifest) {
		t.Fatalf("empty source should return ErrInvalidManifest, got: %v", err)
	}
}

func TestValidateReproducerManifest_ReproducerIntegrity(t *testing.T) {
	r := &iket.Reproducer{
		Version:   iket.ReproducerVersion,
		StepID:    1,
		Rows:      []iket.ReproducerRow{{Kind: iket.RowDecode, Seq: 1, SeqLen: 1, Tokens: []int32{1}, Output: true}},
		KVSource:  iket.KVPrefill,
		KVHash:    "0000000000000000000000000000000000000000000000000000000000000000",
		Eager:     true,
		Kernels:   []iket.ReproducerKernel{{Name: "k", ModuleHash: "0000000000000000000000000000000000000000000000000000000000000000"}},
		DType:     "float16",
		InputHash: "bad_hash_00000000000000000000000000000000000000000000000000000000",
	}

	m := &diag.ReproducerManifest{
		Source:     diag.DefaultReproducerPTX,
		Inputs:     []uint64{1},
		Shape:      []uint64{1, 1, 32},
		Grid:       [3]uint32{1, 1, 1},
		Block:      [3]uint32{32, 1, 1},
		Reproducer: r,
	}
	if err := diag.ValidateReproducerManifest(m); !errors.Is(err, diag.ErrInvalidManifest) {
		t.Fatalf("corrupt reproducer input hash should fail ValidateReproducerManifest, got: %v", err)
	}
}

func TestEscalateToReproducer_InvalidOutputDir(t *testing.T) {
	// Relative path must be rejected
	opts := diag.EscalateOptions{
		OutputDir: "relative/path",
	}
	stuckErr := &iket.StuckSegmentError{Segment: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0, Slot: 0, Polls: 1}
	if _, err := diag.EscalateToReproducer(context.Background(), stuckErr, opts); err == nil {
		t.Fatal("relative OutputDir should be rejected")
	}

	// Empty path must be rejected
	opts.OutputDir = ""
	if _, err := diag.EscalateToReproducer(context.Background(), stuckErr, opts); err == nil {
		t.Fatal("empty OutputDir should be rejected")
	}
}

func TestEscalateToReproducer_UnsupportedIncident(t *testing.T) {
	dir := filepath.Join(canonicalTempDir(t), "unsupported")
	opts := diag.EscalateOptions{OutputDir: dir}
	if _, err := diag.EscalateToReproducer(context.Background(), 12345, opts); !errors.Is(err, diag.ErrUnsupportedIncident) {
		t.Fatalf("unsupported incident type should return ErrUnsupportedIncident, got: %v", err)
	}
}

func TestEscalateToReproducer_StuckSegmentError(t *testing.T) {
	dir := filepath.Join(canonicalTempDir(t), "stuck_segment_pkg")
	stuckErr := &iket.StuckSegmentError{
		Segment: 2,
		CTAID:   [3]int{3, 0, 0},
		WarpID:  2,
		Slot:    1,
		Polls:   6,
	}

	opts := diag.EscalateOptions{
		OutputDir: dir,
		TestName:  "TestStuckSegmentDeadlock",
	}

	res, err := diag.EscalateToReproducer(context.Background(), stuckErr, opts)
	if err != nil {
		t.Fatalf("EscalateToReproducer(stuckErr): %v", err)
	}
	if res == nil {
		t.Fatal("expected non-nil ExportResult")
	}
	if res.OutputDir != dir {
		t.Errorf("res.OutputDir = %s, want %s", res.OutputDir, dir)
	}

	// Verify launch geometry maps CTAID and WarpID
	if res.Case.Grid != [3]uint32{4, 1, 1} {
		t.Errorf("res.Case.Grid = %v, want [4, 1, 1]", res.Case.Grid)
	}
	if res.Case.Block != [3]uint32{96, 1, 1} { // (2 + 1) * 32 = 96
		t.Errorf("res.Case.Block = %v, want [96, 1, 1]", res.Case.Block)
	}

	// Verify standalone compilability
	compileStandaloneTest(t, dir)
}

func TestEscalateToReproducer_IKETIncident(t *testing.T) {
	dir := filepath.Join(canonicalTempDir(t), "iket_incident_pkg")

	// 1. Untriggered incident returns ErrIncidentNotTriggered
	untriggered := &iket.IKETIncident{
		Triggered: false,
	}
	opts := diag.EscalateOptions{OutputDir: dir}
	if _, err := diag.EscalateToReproducer(context.Background(), untriggered, opts); !errors.Is(err, diag.ErrIncidentNotTriggered) {
		t.Fatalf("untriggered incident should return ErrIncidentNotTriggered, got: %v", err)
	}

	// 2. Triggered incident exports cleanly
	triggered := &iket.IKETIncident{
		Triggered: true,
		Reason:    "iket_p99_exceeded:attention",
		Regions: []iket.RegionSummary{
			{Name: "gemm1", Ranges: 10, MaxDurNs: 50000},
			{Name: "softmax", Ranges: 10, MaxDurNs: 20000},
			{Name: "gemm2", Ranges: 10, MaxDurNs: 60000},
		},
	}

	res, err := diag.EscalateToReproducer(context.Background(), triggered, opts)
	if err != nil {
		t.Fatalf("EscalateToReproducer(triggered): %v", err)
	}
	if res == nil {
		t.Fatal("expected non-nil ExportResult")
	}

	// Verify standalone compilability
	compileStandaloneTest(t, dir)
}

func TestEscalateToReproducer_DeviceRingLatencySpike(t *testing.T) {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 1000,
	})
	if err != nil {
		t.Fatalf("New recorder: %v", err)
	}
	defer rec.Close()

	ring, err := iket.NewDeviceRing(rec, iket.DeviceRingConfig{
		Window:               5 * time.Second,
		StepLatencyThreshold: 50 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewDeviceRing: %v", err)
	}
	defer ring.Stop()

	ctx := context.Background()
	now := time.Now().UnixNano()

	// Push synthetic activities
	ring.PushActivity(cuptix.ActivityRecord{
		Name:     "serve_attention_kernel",
		Start:    uint64(now),
		End:      uint64(now + 60_000_000),
		Complete: true,
	})
	ring.PushPMSample(cuptix.PMSample{
		StartTimestamp: uint64(now),
		EndTimestamp:   uint64(now + 60_000_000),
		DurationNs:     60_000_000,
		Values:         map[string]float64{"sm__throughput": 95.5},
	})

	dir := filepath.Join(canonicalTempDir(t), "device_ring_spike_pkg")
	opts := diag.EscalateOptions{
		OutputDir: dir,
		TestName:  "TestDeviceRingLatencySpike",
	}

	// 1. Step under threshold (20ms < 50ms) -> ErrIncidentNotTriggered
	resUntriggered, errUntriggered := diag.EscalateDeviceRingStep(ctx, ring, 1, "decode", now, now+20_000_000, opts)
	if !errors.Is(errUntriggered, diag.ErrIncidentNotTriggered) {
		t.Fatalf("untriggered step should return ErrIncidentNotTriggered, got: %v (res: %v)", errUntriggered, resUntriggered)
	}

	// 2. Step exceeding threshold (100ms > 50ms) -> triggered snapshot and export
	startNs := now + 50_000_000
	endNs := startNs + 100_000_000 // 100ms duration

	// Also verify ObserveStep writes a snapshot bundle
	var buf bytes.Buffer
	manifest, lb, err := ring.ObserveStep(ctx, &buf, 2, "decode", startNs, endNs)
	if err != nil {
		t.Fatalf("ObserveStep: %v", err)
	}
	if manifest == nil || lb == nil {
		t.Fatal("expected ObserveStep to trigger snapshot")
	}

	bundle, err := iket.ReadBundle(&buf)
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}

	// Escalate the bundle directly
	res, err := diag.EscalateToReproducer(ctx, bundle, opts)
	if err != nil {
		t.Fatalf("EscalateToReproducer(bundle): %v", err)
	}
	if res == nil {
		t.Fatal("expected non-nil ExportResult")
	}

	// Verify standalone compilability
	compileStandaloneTest(t, dir)
}

func TestEscalateDeviceRingStep_Direct(t *testing.T) {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 1000,
	})
	if err != nil {
		t.Fatalf("New recorder: %v", err)
	}
	defer rec.Close()

	ring, err := iket.NewDeviceRing(rec, iket.DeviceRingConfig{
		Window:               5 * time.Second,
		StepLatencyThreshold: 40 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewDeviceRing: %v", err)
	}
	defer ring.Stop()

	ctx := context.Background()
	now := time.Now().UnixNano()

	dir := filepath.Join(canonicalTempDir(t), "direct_step_pkg")
	opts := diag.EscalateOptions{
		OutputDir: dir,
		TestName:  "TestDirectStepSpike",
	}

	// Step duration 80ms > 40ms -> escalates directly
	res, err := diag.EscalateDeviceRingStep(ctx, ring, 5, "prefill", now, now+80_000_000, opts)
	if err != nil {
		t.Fatalf("EscalateDeviceRingStep: %v", err)
	}
	if res == nil {
		t.Fatal("expected non-nil ExportResult")
	}

	// Verify standalone compilability
	compileStandaloneTest(t, dir)
}
