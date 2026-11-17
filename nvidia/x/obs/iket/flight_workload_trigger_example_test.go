package iket_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
	"time"
)

// This example provider performs no native acquisition or trace production.
type exampleWorkloadCapture struct{}

func (exampleWorkloadCapture) Capture(context.Context, *iket.Recorder, iket.TriggerRequest, func()) (iket.CaptureReport, error) {
	return iket.CaptureReport{Provider: "host_fake", Closed: true}, nil
}

func newWorkloadExample() (*iket.WorkloadTrigger, func(), error) {
	recorder, err := iket.New(iket.FlightConfig{Capacity: 8})
	if err != nil {
		return nil, nil, err
	}
	if err := recorder.Start(); err != nil {
		return nil, nil, err
	}
	budgets := iket.DefaultBudgets()
	budgets.HysteresisCount = 1
	coordinator, err := iket.NewEscalationCoordinator(recorder, budgets,
		iket.WithClock(iket.NewFakeClock(time.Unix(1, 0))),
		iket.WithResourceSampler(&iket.FakeResourceSampler{}),
		iket.WithCUPTINegotiator(&iket.FakeCUPTINegotiator{}),
		iket.WithIncidentCapture(exampleWorkloadCapture{}))
	if err != nil {
		recorder.Stop()
		return nil, nil, err
	}
	cleanup := func() { coordinator.Stop(); recorder.Stop() }
	if err := coordinator.Arm(); err != nil {
		cleanup()
		return nil, nil, err
	}
	bridge, err := iket.NewWorkloadTrigger(iket.WorkloadTriggerConfig{
		Provider: "triton", Version: "25.06", Metric: "nv_inference_queue_duration_us", Unit: "us",
		Mode: "counter_delta", TimeSource: "collector_observation",
		Labels: map[string]string{"model": "example", "version": "1"}, TenantID: "host-example",
		WindowDuration: time.Second, StaticThreshold: 20,
		Detector: iket.DetectorConfig{Mode: "rolling", Window: 2, Warmup: 1, Delta: 5, MaxGap: time.Second},
	}, coordinator)
	if err != nil {
		cleanup()
		return nil, nil, err
	}
	return bridge, cleanup, nil
}

func observeWorkloadExample(bridge *iket.WorkloadTrigger, index int64, before, after string) (iket.WorkloadTriggerResult, error) {
	ctx := context.Background()
	source := telemetry.WorkloadSource{Provider: "triton", Version: "25.06", RunID: "constructed-example", Phase: "steady", ClockDomain: "example-clock", ClockEpochID: "example-epoch"}
	read := func(value string, when int64) (telemetry.WorkloadExport, error) {
		raw := "# TYPE nv_inference_queue_duration_us counter\nnv_inference_queue_duration_us{model=\"example\",version=\"1\"} " + value + "\n"
		e, err := telemetry.ReadServingExposition(ctx, strings.NewReader(raw), source, telemetry.WorkloadLimits{})
		if err != nil {
			return e, err
		}
		return telemetry.StampWorkloadSnapshot(e, when, source.ClockDomain, source.ClockEpochID)
	}
	window := iket.WorkloadTriggerWindow{StartNanos: index * int64(time.Second), EndNanos: (index + 1) * int64(time.Second), ClockDomain: source.ClockDomain, ClockEpochID: source.ClockEpochID}
	a, err := read(before, window.StartNanos)
	if err != nil {
		return iket.WorkloadTriggerResult{}, err
	}
	b, err := read(after, window.EndNanos)
	if err != nil {
		return iket.WorkloadTriggerResult{}, err
	}
	return bridge.Observe(ctx, a, b, window)
}

func ExampleNewWorkloadTrigger() {
	bridge, cleanup, err := newWorkloadExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	defer cleanup()
	result, err := observeWorkloadExample(bridge, 0, "0", "10")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(result.Decision.Reason, result.Incident == nil)
	// Output: warmup true
}

func ExampleWorkloadTrigger_Observe() {
	bridge, cleanup, err := newWorkloadExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	defer cleanup()
	if _, err := observeWorkloadExample(bridge, 0, "0", "10"); err != nil {
		fmt.Println(err)
		return
	}
	result, err := observeWorkloadExample(bridge, 1, "10", "40")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(result.Decision.Reason, result.ExactValue, result.StaticExceeded)
	fmt.Println(result.Incident.Capture.Provider, "native startup:", result.Incident.Capture.Started)
	// Output:
	// high_anomaly 30 true
	// host_fake native startup: false
}
