package iket_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/iket"
	"time"
)

func ExampleNewDetector() {
	d, err := iket.NewDetector(iket.DetectorConfig{
		Mode: "rolling", Window: 3, Warmup: 3, Delta: 5, MaxGap: time.Second,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	recorder, err := iket.New(iket.FlightConfig{Capacity: 10})
	if err != nil {
		fmt.Println(err)
		return
	}
	coordinator, err := iket.NewEscalationCoordinator(recorder, iket.DefaultBudgets())
	if err != nil {
		fmt.Println(err)
		return
	}
	defer coordinator.Stop()
	for i, v := range []float64{10, 10, 10, 30} {
		result := d.Observe(iket.DetectorObservation{
			Metric: "latency", Unit: "ms", Epoch: "process-1", Clock: "mono-1",
			Timestamp: int64(i), Value: v, Available: true,
		})
		if result.Anomaly {
			// The existing coordinator independently decides capture admission.
			request := iket.TriggerRequest{Reason: result.Reason,
				MetricName: "latency", MetricValue: v, Threshold: result.Threshold}
			fmt.Println(request.Reason, request.Threshold)
			receipt, _ := coordinator.Trigger(context.Background(), request)
			// No capture is admitted by this disarmed coordinator.
			fmt.Println(receipt.Outcome, receipt.RefusalReason)
		}
	}
	// Output:
	// high_anomaly 15
	// refused disarmed
}

func ExampleDetector_Observe() {
	d, _ := iket.NewDetector(iket.DetectorConfig{
		Mode: "ewma", Alpha: .25, Warmup: 3, Delta: 5, MaxGap: time.Second,
	})
	result := d.Observe(iket.DetectorObservation{Available: false})
	fmt.Println(result.Ready, result.Reason)
	// Output: false missing
}
