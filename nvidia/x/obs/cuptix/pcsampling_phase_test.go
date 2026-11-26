package cuptix

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

func testPhaseConfig() PhaseConfig {
	return PhaseConfig{
		Config: testPublicConfig(),
		Limits: PhaseLimits{
			MaxBatches:   2,
			DrainTimeout: 500 * time.Millisecond,
		},
	}
}

// TestPhaseCaptureValidation verifies pre-flight validation of context, limits, and configuration.
func TestPhaseCaptureValidation(t *testing.T) {
	validWorkload := func(context.Context) error { return nil }
	validSync := func() error { return nil }

	tests := []struct {
		name     string
		ctx      driver.Context
		cfg      func(*PhaseConfig)
		syncFn   func() error
		workload func(context.Context) error
		wantErr  string
	}{
		{
			name:     "zero context",
			ctx:      0,
			cfg:      func(*PhaseConfig) {},
			syncFn:   validSync,
			workload: validWorkload,
			wantErr:  "invalid context",
		},
		{
			name: "zero max batches",
			ctx:  5,
			cfg: func(c *PhaseConfig) {
				c.Limits.MaxBatches = 0
			},
			syncFn:   validSync,
			workload: validWorkload,
			wantErr:  "invalid phase limits",
		},
		{
			name: "zero drain timeout",
			ctx:  5,
			cfg: func(c *PhaseConfig) {
				c.Limits.DrainTimeout = 0
			},
			syncFn:   validSync,
			workload: validWorkload,
			wantErr:  "invalid phase limits",
		},
		{
			name:     "nil workload",
			ctx:      5,
			cfg:      func(*PhaseConfig) {},
			syncFn:   validSync,
			workload: nil,
			wantErr:  "nil workload function",
		},
		{
			name:     "nil sync",
			ctx:      5,
			cfg:      func(*PhaseConfig) {},
			syncFn:   nil,
			workload: validWorkload,
			wantErr:  "nil synchronize function",
		},
		{
			name: "max batches exceeds max reads",
			ctx:  5,
			cfg: func(c *PhaseConfig) {
				c.Config.MaxReads = 2
				c.Limits.MaxBatches = 5
			},
			syncFn:   validSync,
			workload: validWorkload,
			wantErr:  "phase max batches exceeds session max reads",
		},
		{
			name: "invalid pc sampling config",
			ctx:  5,
			cfg: func(c *PhaseConfig) {
				c.Config.Period = 35 // invalid period
			},
			syncFn:   validSync,
			workload: validWorkload,
			wantErr:  "invalid sampling configuration or limits",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testPhaseConfig()
			tt.cfg(&cfg)
			_, err := capturePhase(context.Background(), tt.ctx, cfg, nil, tt.syncFn, tt.workload)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("expected error containing %q, got %v", tt.wantErr, err)
			}
		})
	}
}

// TestPhaseCaptureLifecycle tests normal lifecycle execution:
// start -> workload -> sync -> stop -> drain -> close.
func TestPhaseCaptureLifecycle(t *testing.T) {
	var callOrder []string
	var mu sync.Mutex
	record := func(op string) {
		mu.Lock()
		defer mu.Unlock()
		callOrder = append(callOrder, op)
	}

	api := testPublicControlAPI()
	origStart := api.start
	api.start = func(p *cupti.PCSamplingStartParams) error {
		record("native_start")
		return origStart(p)
	}
	origStop := api.stop
	api.stop = func(p *cupti.PCSamplingStopParams) error {
		record("native_stop")
		return origStop(p)
	}
	origDisable := api.disable
	api.disable = func(p *cupti.PCSamplingDisableParams) error {
		record("native_disable")
		return origDisable(p)
	}

	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, api, testPublicInventory, testPublicNames, testPublicOnePC)
	}

	cfg := testPhaseConfig()
	cfg.Config.MaxReads = 3
	cfg.Limits.MaxBatches = 2

	syncCalled := false
	syncFn := func() error {
		record("sync")
		syncCalled = true
		return nil
	}

	workloadCalled := false
	workload := func(ctx context.Context) error {
		record("workload")
		workloadCalled = true
		return nil
	}

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, syncFn, workload)
	if err != nil {
		t.Fatalf("capturePhase failed: %v", err)
	}

	if !workloadCalled || !syncCalled {
		t.Fatalf("workloadCalled=%v, syncCalled=%v", workloadCalled, syncCalled)
	}

	// Verify order: start -> workload -> sync -> stop -> disable
	expectedOrder := []string{"native_start", "workload", "sync", "native_stop", "native_disable"}
	if len(callOrder) != len(expectedOrder) {
		t.Fatalf("unexpected call order: %v, want: %v", callOrder, expectedOrder)
	}
	for i, op := range expectedOrder {
		if callOrder[i] != op {
			t.Fatalf("call order at %d: got %s, want %s", i, callOrder[i], op)
		}
	}

	if !report.Info.Closed {
		t.Fatal("expected session to be closed")
	}
	if report.BatchesDrained == 0 {
		t.Fatal("expected at least one batch drained")
	}
	if report.TotalSamples == 0 {
		t.Fatal("expected non-zero total samples")
	}
	if report.Loss() {
		t.Fatalf("expected no loss, got %d dropped samples, %d remaining PC records", report.DroppedSamples, report.RemainingPCs)
	}
}

// TestPhaseCaptureWorkloadFailure verifies that workload errors are reported separately,
// synchronization is still attempted, and session is cleanly closed without leaking resources.
func TestPhaseCaptureWorkloadFailure(t *testing.T) {
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicEmptyQuery)
	}

	cfg := testPhaseConfig()
	expectedWorkloadErr := errors.New("workload failed")

	syncAttempted := false
	syncFn := func() error {
		syncAttempted = true
		return nil
	}

	workload := func(ctx context.Context) error {
		return expectedWorkloadErr
	}

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, syncFn, workload)
	if err == nil || !errors.Is(err, expectedWorkloadErr) {
		t.Fatalf("expected error wrapping %v, got %v", expectedWorkloadErr, err)
	}

	if !syncAttempted {
		t.Fatal("expected sync to be attempted even if workload fails")
	}
	if !errors.Is(report.WorkloadErr, expectedWorkloadErr) {
		t.Fatalf("expected report.WorkloadErr = %v, got %v", expectedWorkloadErr, report.WorkloadErr)
	}
	if !report.Info.Closed {
		t.Fatal("expected session to be cleanly closed on workload failure")
	}
}

// TestPhaseCaptureCancellation verifies context cancellation is reported separately in report.Canceled.
func TestPhaseCaptureCancellation(t *testing.T) {
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicEmptyQuery)
	}

	cfg := testPhaseConfig()

	ctx, cancel := context.WithCancel(context.Background())

	workload := func(ctx context.Context) error {
		cancel()
		<-ctx.Done()
		return ctx.Err()
	}

	report, err := capturePhase(ctx, 5, cfg, mockStarter, func() error { return nil }, workload)
	if err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	if !report.Canceled {
		t.Fatal("expected report.Canceled = true")
	}
	if !report.Info.Closed {
		t.Fatal("expected session closed")
	}
}

// TestPhaseCaptureConsumerFailure verifies consumer errors are reported separately in report.ConsumerErr.
func TestPhaseCaptureConsumerFailure(t *testing.T) {
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicOnePC)
	}

	consumerFailure := errors.New("consumer sink write error")
	cfg := testPhaseConfig()
	cfg.Consumer = func(b Batch) error {
		return consumerFailure
	}

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, func() error { return nil }, func(context.Context) error { return nil })
	_ = err
	if !errors.Is(report.ConsumerErr, consumerFailure) {
		t.Fatalf("expected report.ConsumerErr = %v, got %v", consumerFailure, report.ConsumerErr)
	}
	if !report.Info.Closed {
		t.Fatal("expected session closed")
	}
}

// TestPhaseCaptureLossReporting tests that dropped samples and hardware overflow
// are reported separately in the PhaseReport.
func TestPhaseCaptureLossReporting(t *testing.T) {
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		queryWithLoss := func(p *cupti.PCSamplingGetDataParams) error {
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalNumPcs = 1
			d.TotalSamples = 100
			d.DroppedSamples = 25
			d.HardwareBufferFull = 1
			pcs := unsafe.Slice((*cupti.PCSamplingPCData)(nativePointer(d.PPcData)), int(d.CollectNumPcs))
			pcs[0].FunctionName = 99
			pcs[0].StallReasonCount = 1
			reasons := unsafe.Slice((*cupti.PCSamplingStallReason)(nativePointer(pcs[0].StallReason)), 1)
			reasons[0] = cupti.PCSamplingStallReason{PcSamplingStallReasonIndex: 7, Samples: 10}
			return nil
		}
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, queryWithLoss)
	}

	cfg := testPhaseConfig()
	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, func() error { return nil }, func(context.Context) error { return nil })
	_ = err

	if report.DroppedSamples < 25 {
		t.Fatalf("expected DroppedSamples >= 25, got %d", report.DroppedSamples)
	}
	if !report.HardwareFull {
		t.Fatal("expected HardwareFull = true")
	}
	if !report.Loss() {
		t.Fatal("expected report.Loss() = true")
	}
}

// TestPhaseCaptureRemainingPCs verifies that when MaxBatches limits drainage,
// the PC records the native read reports remaining are reported in
// RemainingPCs. They count records, not samples, and are not added to the
// dropped sample count.
func TestPhaseCaptureRemainingPCs(t *testing.T) {
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		queryRemaining := func(p *cupti.PCSamplingGetDataParams) error {
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalNumPcs = 1
			d.TotalSamples = 50
			d.RemainingNumPcs = 120
			pcs := unsafe.Slice((*cupti.PCSamplingPCData)(nativePointer(d.PPcData)), int(d.CollectNumPcs))
			pcs[0].FunctionName = 99
			pcs[0].StallReasonCount = 1
			reasons := unsafe.Slice((*cupti.PCSamplingStallReason)(nativePointer(pcs[0].StallReason)), 1)
			reasons[0] = cupti.PCSamplingStallReason{PcSamplingStallReasonIndex: 7, Samples: 5}
			return nil
		}
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, queryRemaining)
	}

	cfg := testPhaseConfig()
	cfg.Limits.MaxBatches = 1
	cfg.Config.MaxReads = 2

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, func() error { return nil }, func(context.Context) error { return nil })
	if err != nil {
		t.Fatalf("capturePhase error: %v", err)
	}

	if report.RemainingPCs != 120 {
		t.Fatalf("RemainingPCs = %d PC records, want 120", report.RemainingPCs)
	}
	if report.DroppedSamples != 0 {
		t.Fatalf("DroppedSamples = %d, want 0: remaining PC records are not dropped samples", report.DroppedSamples)
	}
	if !report.Loss() {
		t.Fatal("expected Loss() = true due to remaining PC records")
	}
}

// TestPhaseReportCountsNoRemainingSamples verifies that the report carries
// no remaining sample count. Native output reports remaining PC records, not
// samples, so such a field could only ever be zero.
func TestPhaseReportCountsNoRemainingSamples(t *testing.T) {
	if f, ok := reflect.TypeFor[PhaseReport]().FieldByName("RemainingSamples"); ok {
		t.Fatalf("PhaseReport has field %s %v; native output counts remaining PC records, not samples", f.Name, f.Type)
	}
}

// remainingSumStarter starts a session whose reads each report one PC
// record remaining and whose post-disable final batch reports final.
func remainingSumStarter(final uint64) func(driver.Context, PCSamplingConfig) (*PCSamplingSession, error) {
	return func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		api := testPublicControlAPI()
		set := api.set
		var output uintptr
		api.set = func(p *cupti.PCSamplingConfigurationInfoParams) error {
			for _, a := range unsafe.Slice((*cupti.PCSamplingConfigurationInfo)(nativePointer(p.PPCSamplingConfigurationInfo)), int(p.NumAttributes)) {
				if a.AttributeType == cupti.PcSamplingConfigurationAttrTypeSamplingDataBuffer {
					output = uintptr(a.AttributeData[0])
				}
			}
			return set(p)
		}
		api.disable = func(*cupti.PCSamplingDisableParams) error {
			if output == 0 {
				return errors.New("no output buffer configured")
			}
			p := cupti.PCSamplingGetDataParams{PcSamplingData: output}
			if err := testPublicOnePC(&p); err != nil {
				return err
			}
			d := (*cupti.PCSamplingData)(nativePointer(output))
			d.TotalSamples, d.RemainingNumPcs = 20, uint(final)
			return nil
		}
		query := func(p *cupti.PCSamplingGetDataParams) error {
			if err := testPublicOnePC(p); err != nil {
				return err
			}
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalSamples, d.RemainingNumPcs = 10, 1
			return nil
		}
		return startSession(ctx, cfg, api, testPublicInventory, testPublicNames, query)
	}
}

// TestPhaseCaptureRemainingPCsSum verifies that RemainingPCs adds the count a
// read after Stop reported to the count the final batch reported. The two
// counts may describe the same records, so the sum can exceed the number of
// distinct records left behind; it is never smaller than either count.
func TestPhaseCaptureRemainingPCsSum(t *testing.T) {
	tests := []struct {
		name  string
		final uint64 // PC records the final batch reports remaining
		want  uint64 // after Stop read (1) plus final
	}{
		{"final batch empty", 0, 1},
		{"final batch reports one", 1, 2},
		{"final batch reports more", 5, 6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testPhaseConfig()
			cfg.Limits.MaxBatches, cfg.Config.MaxReads = 1, 2
			// Close reports remaining records in the final batch as an
			// error; this test checks the report, not that error.
			r, _ := capturePhase(context.Background(), 5, cfg, remainingSumStarter(tt.final), func() error { return nil }, func(context.Context) error { return nil })
			if !r.DrainLimited {
				t.Fatal("DrainLimited = false, want true")
			}
			if !r.FinalBatch {
				t.Fatal("FinalBatch = false, want true")
			}
			if r.RemainingPCs != tt.want {
				t.Fatalf("RemainingPCs = %d PC records, want %d", r.RemainingPCs, tt.want)
			}
			if r.DroppedSamples != 0 {
				t.Fatalf("DroppedSamples = %d, want 0", r.DroppedSamples)
			}
		})
	}
}

// TestPhaseCaptureReadErrorRemainingPCs verifies that when the only read
// after Stop fails, the PC records it reported remaining are still reported
// in RemainingPCs and count as loss. The failure is the drain error, not the
// batch limit, so DrainLimited and FinalDrained stay false.
func TestPhaseCaptureReadErrorRemainingPCs(t *testing.T) {
	for _, n := range []uint64{1, 3, 120} {
		starter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
			query := func(p *cupti.PCSamplingGetDataParams) error {
				d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
				d.RemainingNumPcs = uint(n)
				return errors.New("injected drain failure")
			}
			return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, query)
		}
		r, err := capturePhase(context.Background(), 5, testPhaseConfig(), starter, func() error { return nil }, func(context.Context) error { return nil })
		if err == nil || !strings.Contains(err.Error(), "injected drain failure") {
			t.Fatalf("remaining %d: capturePhase error = %v, want the drain failure", n, err)
		}
		if r.RemainingPCs != n {
			t.Errorf("remaining %d: RemainingPCs = %d PC records, want %d", n, r.RemainingPCs, n)
		}
		if !r.Loss() {
			t.Errorf("remaining %d: Loss() = false, want true", n)
		}
		if r.DrainLimited || r.FinalDrained {
			t.Errorf("remaining %d: DrainLimited = %v, FinalDrained = %v, want false, false", n, r.DrainLimited, r.FinalDrained)
		}
		if r.DroppedSamples != 0 {
			t.Errorf("remaining %d: DroppedSamples = %d, want 0", n, r.DroppedSamples)
		}
	}
}

// TestPhaseCaptureConcurrentDrainConsumer verifies the full concurrent ring buffer drain path.
func TestPhaseCaptureConcurrentDrainConsumer(t *testing.T) {
	var queryCalls int32
	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		cfg.BufferCount = 3
		cfg.MaxReads = 10
		query := func(p *cupti.PCSamplingGetDataParams) error {
			n := atomic.AddInt32(&queryCalls, 1)
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalNumPcs = 1
			d.TotalSamples = uint64(n * 10)
			pcs := unsafe.Slice((*cupti.PCSamplingPCData)(nativePointer(d.PPcData)), int(d.CollectNumPcs))
			pcs[0].FunctionName = 0x1000
			pcs[0].StallReasonCount = 1
			reasons := unsafe.Slice((*cupti.PCSamplingStallReason)(nativePointer(pcs[0].StallReason)), 1)
			reasons[0] = cupti.PCSamplingStallReason{PcSamplingStallReasonIndex: 7, Samples: 1}
			return nil
		}
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, query)
	}

	var consumedBatches []Batch
	var cMu sync.Mutex

	cfg := testPhaseConfig()
	cfg.Config.BufferCount = 3
	cfg.Config.MaxOutputBytes = 608
	cfg.Config.MaxNames = 10
	cfg.Config.MaxReads = 10
	cfg.Limits.MaxBatches = 8
	cfg.Consumer = func(b Batch) error {
		cMu.Lock()
		consumedBatches = append(consumedBatches, b)
		cMu.Unlock()
		return nil
	}

	workload := func(ctx context.Context) error {
		time.Sleep(10 * time.Millisecond)
		return nil
	}

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, func() error { return nil }, workload)
	if err != nil {
		t.Fatalf("capturePhase: %v", err)
	}

	if !report.Info.Closed {
		t.Fatal("expected session closed")
	}
	if report.BatchesDrained == 0 {
		t.Fatal("expected batches drained")
	}
	cMu.Lock()
	count := len(consumedBatches)
	cMu.Unlock()
	if count == 0 {
		t.Fatal("expected consumer to receive batches")
	}
}

// TestPhaseCaptureNoPrematureTeardown verifies resources are not destroyed while
// collection or drain consumer is running.
func TestPhaseCaptureNoPrematureTeardown(t *testing.T) {
	sessionDestroyed := false
	consumerActive := false
	var mu sync.Mutex

	mockStarter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		cfg.BufferCount = 3
		cfg.MaxReads = 10
		api := testPublicControlAPI()
		origDisable := api.disable
		api.disable = func(p *cupti.PCSamplingDisableParams) error {
			mu.Lock()
			if consumerActive {
				mu.Unlock()
				t.Error("native disable called while consumer was still active")
				return errors.New("premature teardown")
			}
			sessionDestroyed = true
			mu.Unlock()
			return origDisable(p)
		}
		return startSession(ctx, cfg, api, testPublicInventory, testPublicNames, testPublicOnePC)
	}

	cfg := testPhaseConfig()
	cfg.Config.BufferCount = 3
	cfg.Config.MaxOutputBytes = 608
	cfg.Config.MaxNames = 10
	cfg.Config.MaxReads = 10
	cfg.Limits.MaxBatches = 5
	cfg.Consumer = func(b Batch) error {
		mu.Lock()
		consumerActive = true
		mu.Unlock()
		time.Sleep(5 * time.Millisecond)
		mu.Lock()
		consumerActive = false
		mu.Unlock()
		return nil
	}

	report, err := capturePhase(context.Background(), 5, cfg, mockStarter, func() error { return nil }, func(context.Context) error {
		return nil
	})
	if err != nil {
		t.Fatalf("capturePhase error: %v", err)
	}
	mu.Lock()
	destroyed := sessionDestroyed
	mu.Unlock()
	if !destroyed {
		t.Fatal("expected session to be cleanly destroyed at end of phase")
	}
	if !report.Info.Closed {
		t.Fatal("expected report.Info.Closed = true")
	}
}

// TestPhaseCaptureUnattributed is the capture a peer lane reported as a
// success: CUPTI counted 297,527 samples, called every one non-user, and
// returned no PC. The phase must fail, and still carry the totals.
func TestPhaseCaptureUnattributed(t *testing.T) {
	nonUser := func(total, nonUser uint64) func(*cupti.PCSamplingGetDataParams) error {
		first := true
		return func(p *cupti.PCSamplingGetDataParams) error {
			if !first {
				return nil
			}
			first = false
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalSamples, d.NonUsrKernelsTotalSamples = total, nonUser
			return nil
		}
	}
	for _, tt := range []struct {
		name                     string
		query                    func(*cupti.PCSamplingGetDataParams) error
		total, nonUserN, records uint64
		unattributed             bool
	}{
		{"all non-user", nonUser(297527, 297527), 297527, 297527, 0, true},
		{"samples, no PCs, none marked non-user", nonUser(12, 0), 12, 0, 0, true},
		{"no samples", testPublicEmptyQuery, 0, 0, 0, false},
		{"one PC", testPublicOnePC, 0, 0, 0, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			api := testPublicControlAPI()
			api.driver = func() (int, error) { return 13050, nil }
			starter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
				return startSession(ctx, cfg, api, testPublicInventory, testPublicNames, tt.query)
			}
			report, err := capturePhase(context.Background(), 5, testPhaseConfig(), starter, func() error { return nil }, func(context.Context) error { return nil })
			if errors.Is(err, ErrNoUserPCs) != tt.unattributed || (err != nil) != tt.unattributed {
				t.Fatalf("capturePhase error = %v, want unattributed %v", err, tt.unattributed)
			}
			if (report.Unattributed() != nil) != tt.unattributed {
				t.Errorf("Unattributed = %v, want %v", report.Unattributed(), tt.unattributed)
			}
			if !tt.unattributed {
				if report.TotalSamples != 0 && report.PCRecords == 0 {
					t.Errorf("accepted %d samples with no PC records", report.TotalSamples)
				}
				return
			}
			if report.TotalSamples != tt.total || report.NonUserSamples != tt.nonUserN || report.PCRecords != tt.records {
				t.Errorf("report totals = %d samples, %d non-user, %d PC records; want %d, %d, %d",
					report.TotalSamples, report.NonUserSamples, report.PCRecords, tt.total, tt.nonUserN, tt.records)
			}
			// The error names the sample count and both loaded versions.
			for _, want := range []string{fmt.Sprint(tt.total) + " samples", fmt.Sprintf("CUPTI %d on CUDA driver 13050", report.Info.CUPTIVersion)} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not contain %q", err, want)
				}
			}
			if report.Info.DriverVersion != 13050 || report.Info.CUPTIVersion == 0 {
				t.Errorf("Info versions = CUPTI %d, driver %d", report.Info.CUPTIVersion, report.Info.DriverVersion)
			}
			if !report.Info.Closed {
				t.Error("session left open")
			}
		})
	}
}

// TestPhaseCaptureUnattributedJoinsWorkloadFailure checks that the
// unattributed error joins a workload failure and does not replace it.
func TestPhaseCaptureUnattributedJoinsWorkloadFailure(t *testing.T) {
	first := true
	query := func(p *cupti.PCSamplingGetDataParams) error {
		if first {
			first = false
			d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
			d.TotalSamples, d.NonUsrKernelsTotalSamples = 9, 9
		}
		return nil
	}
	starter := func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, query)
	}
	failed := errors.New("workload failed")
	report, err := capturePhase(context.Background(), 5, testPhaseConfig(), starter, func() error { return nil }, func(context.Context) error { return failed })
	if !errors.Is(err, failed) || !errors.Is(err, ErrNoUserPCs) {
		t.Fatalf("capturePhase error = %v, want the workload failure and ErrNoUserPCs", err)
	}
	if !errors.Is(report.Unattributed(), ErrNoUserPCs) {
		t.Errorf("Unattributed = %v, want ErrNoUserPCs", report.Unattributed())
	}
}

func TestPhaseCaptureRetainsPartialStartupCleanup(t *testing.T) {
	startErr := errors.New("native start refused")
	closeErr := errors.New("native disable failed")
	for _, mode := range []string{"unsupported", "cleaned", "retained"} {
		t.Run(mode, func(t *testing.T) {
			calls := 0
			s := &PCSamplingSession{pending: func() error {
				calls++
				if mode == "retained" && calls == 1 {
					return closeErr
				}
				return nil
			}}
			r, err := capturePhase(t.Context(), 5, testPhaseConfig(), func(driver.Context, PCSamplingConfig) (*PCSamplingSession, error) {
				if mode == "unsupported" {
					return nil, startErr
				}
				return s, startErr
			}, func() error { return nil }, func(context.Context) error {
				t.Fatal("workload ran after startup refusal")
				return nil
			})
			if !errors.Is(err, startErr) || (r.PendingCleanup != nil) != (mode == "retained") {
				t.Fatalf("startup report = %+v, %v", r, err)
			}
			if mode != "retained" {
				return
			}
			if !errors.Is(err, closeErr) || r.PendingCleanup != s || s.Info().Closed {
				t.Fatalf("lost startup cleanup ownership: %+v, %v", r, err)
			}
			if err := s.Close(); err != nil || !s.Info().Closed {
				t.Fatalf("retry did not release startup holder: %v", err)
			}
			if err := s.Close(); err != nil || calls != 2 {
				t.Fatalf("released holder called native cleanup again: %d, %v", calls, err)
			}
		})
	}
}

func TestPhaseCaptureRetainsFailedNativeDisable(t *testing.T) {
	disableErr := errors.New("native disable failed")
	api := testPublicControlAPI()
	failed := true
	api.disable = func(*cupti.PCSamplingDisableParams) error {
		if failed {
			return disableErr
		}
		return nil
	}
	workload := 0
	r, err := capturePhase(t.Context(), 5, testPhaseConfig(), func(ctx driver.Context, cfg PCSamplingConfig) (*PCSamplingSession, error) {
		return startSession(ctx, cfg, api, testPublicInventory, testPublicNames, testPublicOnePC)
	}, func() error { return nil }, func(context.Context) error {
		workload++
		return nil
	})
	if !errors.Is(err, disableErr) || r.PendingCleanup == nil || r.Info.Closed || workload != 1 {
		t.Fatalf("native cleanup report = %+v, workload %d, err %v", r, workload, err)
	}
	failed = false
	_ = r.PendingCleanup.Close() // Earlier collection diagnostics are sticky.
	if !r.PendingCleanup.Info().Closed {
		t.Fatal("owner retry did not confirm native release")
	}
}
