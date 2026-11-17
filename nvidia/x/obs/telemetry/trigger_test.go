package telemetry_test

import (
	"context"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"testing"
	"time"
)

func TestTriggerPolicyMatches(t *testing.T) {
	policy := telemetry.TriggerPolicy{
		MetricName: telemetry.MetricGPUUtilization,
		Threshold:  80.0,
		Comparison: ">",
		TenantID:   "tenant-1",
		Reason:     "high_utilization",
	}

	matchReading := telemetry.Reading{
		Name:     telemetry.MetricGPUUtilization,
		Evidence: telemetry.EvidenceMeasured,
		Value:    85.5,
	}
	if !policy.Matches(matchReading) {
		t.Errorf("expected reading value 85.5 to match threshold > 80.0")
	}

	noMatchReading := telemetry.Reading{
		Name:     telemetry.MetricGPUUtilization,
		Evidence: telemetry.EvidenceMeasured,
		Value:    75.0,
	}
	if policy.Matches(noMatchReading) {
		t.Errorf("expected reading value 75.0 NOT to match threshold > 80.0")
	}

	unavailableReading := telemetry.Reading{
		Name:              telemetry.MetricGPUUtilization,
		Evidence:          telemetry.EvidenceUnavailable,
		UnavailableReason: telemetry.ReasonUnsupported,
		Value:             95.0,
	}
	if policy.Matches(unavailableReading) {
		t.Errorf("unavailable reading must never trigger escalation")
	}

	intReading := telemetry.Reading{
		Name:     telemetry.MetricPowerUsageMW,
		Evidence: telemetry.EvidenceMeasured,
		IsInt:    true,
		IntValue: 350000,
	}
	intPolicy := telemetry.TriggerPolicy{
		MetricName: telemetry.MetricPowerUsageMW,
		Threshold:  300000,
		Comparison: ">=",
	}
	if !intPolicy.Matches(intReading) {
		t.Errorf("expected int reading 350000 to match threshold >= 300000")
	}
}

func TestEvaluateSample(t *testing.T) {
	policies := []telemetry.TriggerPolicy{
		{
			MetricName: telemetry.MetricTemperatureC,
			Threshold:  85.0,
			Comparison: ">",
			Reason:     "overheating",
		},
		{
			MetricName: telemetry.MetricPowerUsageMW,
			Threshold:  400000,
			Comparison: ">",
			Reason:     "power_limit",
		},
	}

	sample := telemetry.Sample{
		Seq: 1,
		Readings: []telemetry.Reading{
			{
				Name:     telemetry.MetricGPUUtilization,
				Evidence: telemetry.EvidenceMeasured,
				Value:    50.0,
			},
			{
				Name:     telemetry.MetricTemperatureC,
				Evidence: telemetry.EvidenceMeasured,
				Value:    88.0,
			},
		},
	}

	reading, matchedPolicy, ok := telemetry.EvaluateSample(sample, policies)
	if !ok {
		t.Fatalf("expected sample to match overheating policy")
	}
	if reading.Name != telemetry.MetricTemperatureC || reading.Value != 88.0 {
		t.Errorf("wrong matched reading: %+v", reading)
	}
	if matchedPolicy.Reason != "overheating" {
		t.Errorf("wrong matched policy reason: %q", matchedPolicy.Reason)
	}
}

func TestCollectorSampleHook(t *testing.T) {
	sampler := telemetry.NewFakeSampler(telemetry.DeviceMetadata{UUID: "GPU-mock-0001"})
	sampler.Enqueue([]telemetry.Reading{
		{
			Name:     telemetry.MetricGPUUtilization,
			Evidence: telemetry.EvidenceMeasured,
			Value:    92.0,
		},
	})

	cfg := telemetry.CollectorConfig{
		IntervalNanos: int64(10 * time.Millisecond),
	}
	collector := telemetry.NewCollector("test-hook", sampler, telemetry.RealClock{}, cfg, nil)

	hookCalled := false
	var hookedSample telemetry.Sample
	collector.SetSampleHook(func(s telemetry.Sample) {
		hookCalled = true
		hookedSample = s
	})

	if err := collector.Step(context.Background()); err != nil {
		t.Fatalf("Step failed: %v", err)
	}

	if !hookCalled {
		t.Fatalf("expected sample hook to be called on Step")
	}
	if len(hookedSample.Readings) != 1 || hookedSample.Readings[0].Value != 92.0 {
		t.Fatalf("hooked sample mismatch: %+v", hookedSample)
	}
}
