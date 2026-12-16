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
		p.Metrics[0].NvmlReturn, p.Metrics[0].Value = nvml.Success, 19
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

func TestGPMSamplerPartialReply(t *testing.T) {
	g := &gpmSampler{capture: func(nvml.GpmSample) error { return nil }}
	g.add(nvml.GpmMetricSmOccupancy)
	g.add(nvml.GpmMetricSmUtil)
	now := time.Unix(1, 0)
	if got, err := g.sample(now); err != nil || len(got) != 0 {
		t.Fatalf("warmup: %v, %v", got, err)
	}
	for i, tc := range []struct {
		status nvml.Result
		value  float64
		err    error
	}{
		{nvml.Success, 42, nil},
		{nvml.Success, 99, nvml.ErrGpuIsLost},
		{nvml.ErrUnknown, 0, nil},
		{nvml.Success, 0, nil},
	} {
		g.measure = func(p *nvml.GpmMetricsGetParams) error {
			m := &p.Metrics[0]
			if i == 0 {
				m.NvmlReturn = nvml.ErrNotSupported
				m = &p.Metrics[1]
			}
			if *m != (nvml.GpmMetric{MetricId: uint32(nvml.GpmMetricSmUtil), NvmlReturn: nvml.ErrUnknown}) {
				t.Errorf("query %d: unexpected input %+v", i, *m)
			}
			if tc.status == nvml.Success {
				m.NvmlReturn, m.Value = tc.status, tc.value
				m.MetricInfo[0] = 1
			}
			return tc.err
		}
		now = now.Add(time.Second)
		got, err := g.sample(now)
		if !errors.Is(err, tc.err) {
			t.Fatalf("query %d: got %v, want %v", i, err, tc.err)
		}
		if err != nil {
			if len(got) != 0 {
				t.Fatalf("query %d: results after failure: %v", i, got)
			}
			continue
		}
		if len(got) == 0 {
			t.Fatalf("query %d: lost metric", i)
		}
		if m := got[len(got)-1]; m.NvmlReturn != tc.status || m.Value != tc.value {
			t.Errorf("query %d: got %+v, want %v %g", i, m, tc.status, tc.value)
		}
		g.discardUnsupported()
		if g.params.NumMetrics != 1 {
			t.Fatalf("query %d: remaining metrics %d, want 1", i, g.params.NumMetrics)
		}
	}
}

func TestGPMSamplerResponseIdentity(t *testing.T) {
	g := &gpmSampler{capture: func(nvml.GpmSample) error { return nil }}
	g.add(nvml.GpmMetricSmUtil)
	start := time.Unix(1, 0)
	if _, err := g.sample(start); err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		g.measure = func(p *nvml.GpmMetricsGetParams) error {
			m := &p.Metrics[0]
			if m.MetricId != uint32(nvml.GpmMetricSmUtil) {
				t.Errorf("call %d reused ID %d", i, m.MetricId)
			}
			if i != 2 {
				m.MetricId = uint32(nvml.GpmMetricSmOccupancy)
			}
			if i == 0 {
				return nvml.ErrUnknown
			}
			m.NvmlReturn = nvml.Success
			return nil
		}
		got, err := g.sample(start.Add(time.Duration(i+1) * time.Second))
		if i != 2 && (err == nil || got != nil) || i == 2 && (err != nil || len(got) != 1) {
			t.Errorf("call %d returned %d metrics, err=%v", i, len(got), err)
		}
	}
}
