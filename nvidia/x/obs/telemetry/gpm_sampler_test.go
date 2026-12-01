package telemetry

import (
	"errors"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

func TestGPMSampler(t *testing.T) {
	g := &gpmSampler{}
	g.add(nvml.GpmMetricSmUtil)
	g.add(nvml.GpmMetricSmOccupancy)
	g.params.Sample1, g.params.Sample2 = 1, 2
	start := time.Unix(1, 0)
	var samples []nvml.GpmSample
	g.capture = func(s nvml.GpmSample) error {
		samples = append(samples, s)
		return nil
	}
	attempts := 0
	g.measure = func(p *nvml.GpmMetricsGetParams) error {
		attempts++
		if attempts == 1 {
			return nvml.ErrUnknown
		}
		p.Metrics[0].Value = 19
		if p.NumMetrics > 1 {
			p.Metrics[1].NvmlReturn = nvml.ErrNotSupported
		}
		return nil
	}
	for _, tc := range []struct {
		ms    int
		count int
		err   error
	}{
		{0, 0, nil}, {100, 0, nil}, {101, 0, nvml.ErrUnknown},
		{102, 2, nil}, {204, 1, nil},
	} {
		got, err := g.sample(start.Add(time.Duration(tc.ms) * time.Millisecond))
		if len(got) != tc.count || !errors.Is(err, tc.err) {
			t.Fatalf("at %d ms got %v, %v", tc.ms, got, err)
		}
		if len(got) != 0 {
			if got[0].Value != 19 {
				t.Fatalf("got value %v", got[0].Value)
			}
			g.discardUnsupported()
		}
	}
	want := []nvml.GpmSample{1, 2, 2, 1}
	for i, sample := range want {
		if len(samples) != len(want) || samples[i] != sample {
			t.Fatalf("captures %v, want %v", samples, want)
		}
	}
}

func TestGPMSamplerSteadyStateAllocations(t *testing.T) {
	g := &gpmSampler{
		capture: func(nvml.GpmSample) error { return nil },
		measure: func(*nvml.GpmMetricsGetParams) error { return nil },
	}
	g.add(nvml.GpmMetricSmUtil)
	now := time.Unix(1, 0)
	got := testing.AllocsPerRun(100, func() {
		now = now.Add(time.Second)
		_, _ = g.sample(now)
		g.discardUnsupported()
	})
	if got != 0 {
		t.Fatalf("allocations per sample = %g, want 0", got)
	}
}
