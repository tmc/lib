package iket_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"log"
	"time"
)

func Example_flightrecorder() {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 1024,
	})
	if err != nil {
		log.Fatal(err)
	}

	if err := rec.Start(); err != nil {
		log.Fatal(err)
	}
	defer rec.Stop()

	// Record an execution observation
	rec.Push(iket.Record{
		TimestampNs:   time.Now().UnixNano(),
		KernelName:    "ds4_moe_expert_dispatch",
		CorrelationID: 42,
		DurationNs:    8500,
	})

	// Preserve recent observations at a workload boundary.
	var buf bytes.Buffer
	manifest, err := rec.Snapshot(context.Background(), &buf, "workload_boundary")
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Snapshot reason: %s (records: %d)\n", manifest.Reason, manifest.GPURecords)

	// Output:
	// Snapshot reason: workload_boundary (records: 1)
}

func ExampleRecorder_Snapshot_withGoTrace() {
	rec, err := iket.New(iket.FlightConfig{
		Window:         5 * time.Second,
		Capacity:       1024,
		GoTraceEnabled: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	if err := rec.Start(); err != nil {
		log.Fatal(err)
	}
	defer rec.Stop()

	rec.SetGoTraceProvider(func(ctx context.Context) ([]byte, error) {
		return []byte("go 1.22 trace payload"), nil
	})

	// Record a GPU execution observation
	now := time.Now()
	rec.Push(iket.Record{
		TimestampNs:   now.UnixNano(),
		KernelName:    "flash_attention_fwd",
		CorrelationID: 101,
		DurationNs:    15000,
	})
	time.Sleep(time.Millisecond)

	// Take a multi-modal snapshot containing both Go trace and GPU records
	var buf bytes.Buffer
	manifest, err := rec.Snapshot(context.Background(), &buf, "latency_spike")
	if err != nil {
		log.Fatal(err)
	}

	bundle, err := iket.ReadBundle(&buf)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Snapshot reason: %s\n", bundle.Manifest.Reason)
	fmt.Printf("GPU records: %d\n", bundle.Manifest.GPURecords)
	fmt.Printf("Has go.trace: %t\n", len(bundle.Files["go.trace"]) > 0)

	// manifest.OverlapReliable reports whether the Go and GPU spans were
	// aligned with a clock uncertainty small enough to trust the overlap, and a
	// caller gates its own conclusions on it:
	//
	//	if manifest.OverlapReliable {
	//		// compare the Go and GPU spans
	//	}
	//
	// The example neither prints nor checks its value. Start never
	// calibrates the clock and this recorder neither configures
	// ClockUncertaintyNs nor calls CalibrateClock, so the uncertainty is
	// unavailable and the value here is always false; printing it would show
	// only that one case. The rules behind it are tested directly, by
	// TestAlignSpansUncertaintyInputs and TestClockUncertaintyPrecedence.
	//
	// What does hold on every host is that the manifest Snapshot returns and
	// the one inside the bundle are the same manifest, so that is what the
	// example reports. It is printed rather than checked with log.Fatal:
	// os.Exit from an example aborts the test binary and takes every other
	// result in the package with it.
	fmt.Printf("Bundle manifest agrees: %t\n",
		bundle.Manifest.OverlapReliable == manifest.OverlapReliable &&
			bundle.Manifest.ClockUncertaintyNs == manifest.ClockUncertaintyNs &&
			bundle.Manifest.ClockUncertaintySource == manifest.ClockUncertaintySource)

	// Output:
	// Snapshot reason: latency_spike
	// GPU records: 1
	// Has go.trace: true
	// Bundle manifest agrees: true
}

func ExampleRecorder_PushSASSMetric() {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 100,
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		log.Fatal(err)
	}
	defer rec.Stop()

	sm := cuptix.SASSMetric{
		PC:           0x100,
		KernelName:   "gemm_wmma",
		TotalSamples: 200,
		Selected:     40,
		Dominant: &cuptix.PipelineStall{
			Name:    "long_scoreboard",
			Percent: 80.0,
		},
	}
	rec.PushSASSMetric(time.Now().UnixNano(), 10, sm)
	fmt.Println("Pushed SASS metric for:", sm.KernelName)
	// Output:
	// Pushed SASS metric for: gemm_wmma
}

func ExampleRecorder_PushPMSample() {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 100,
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		log.Fatal(err)
	}
	defer rec.Stop()

	sample := cuptix.PMSample{
		Index:          0,
		StartTimestamp: 1000,
		EndTimestamp:   2000,
		DurationNs:     1000,
		Values:         map[string]float64{"sm_busy": 95.0},
	}
	rec.PushPMSample(sample)
	fmt.Printf("Pushed PM sample: duration=%dns\n", sample.DurationNs)
	// Output:
	// Pushed PM sample: duration=1000ns
}

func ExampleEscalationCoordinator() {
	rec, err := iket.New(iket.FlightConfig{
		Window:   5 * time.Second,
		Capacity: 100,
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		log.Fatal(err)
	}
	defer rec.Stop()

	budgets := iket.QualificationBudgets()
	budgets.HysteresisCount = 1

	coord, err := iket.NewEscalationCoordinator(rec, budgets, iket.WithResourceSampler(&iket.FakeResourceSampler{}))
	if err != nil {
		log.Fatal(err)
	}
	if err := coord.Arm(); err != nil {
		log.Fatal(err)
	}
	defer coord.Stop()

	receipt, err := coord.Trigger(context.Background(), iket.TriggerRequest{
		TenantID:    "prod-tenant",
		Reason:      "latency_regression",
		MetricName:  "gpu_latency_ms",
		MetricValue: 125.0,
		Threshold:   100.0,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Incident outcome: %s (state: %s)\n", receipt.Outcome, receipt.State)
	// Output:
	// Incident outcome: captured (state: cooldown)
}
