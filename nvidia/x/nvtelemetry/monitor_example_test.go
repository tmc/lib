package nvtelemetry_test

import (
	"fmt"
	"maps"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// l4 is a fake NVML device. Real callers use OpenMonitor, which opens
// the device through NVML.
type l4 struct{ sm uint32 }

func (l4) Temperature(nvml.TemperatureSensors) (uint32, error) { return 58, nil }
func (d l4) ClockInfo(c nvml.ClockType) (uint32, error) {
	if c == nvml.ClockSm {
		return d.sm, nil
	}
	return 6251, nil
}
func (l4) PowerUsage() (uint32, error) { return 71500, nil }
func (l4) UtilizationRates() (nvml.Utilization, error) {
	return nvml.Utilization{Gpu: 97, Memory: 40}, nil
}
func (l4) MemoryInfoV2() (nvml.MemoryV2, error) { return nvml.MemoryV2{}, nvml.ErrNotSupported }
func (l4) CurrentClocksEventReasons() (uint64, error) {
	return nvml.ClocksEventReasonSwPowerCap, nil
}

func ExampleMonitor_Window() {
	// A real caller writes:
	//	m, err := nvtelemetry.OpenMonitor(0, nvtelemetry.MonitorConfig{})
	// The fake clock and long period keep this example to the one sample
	// NewMonitor takes.
	clock := nvtelemetry.NewFakeClock(0, 0)
	m := nvtelemetry.NewMonitor(l4{sm: 2040}, nvtelemetry.MonitorConfig{Clock: clock, Period: time.Minute})
	defer m.Close()

	start := m.Now()
	clock.Advance(10 * time.Millisecond) // the span runs
	attrs := m.Window(start, m.Now()).Attrs()
	for _, k := range slices.Sorted(maps.Keys(attrs)) {
		fmt.Printf("%s=%v\n", k, attrs[k])
	}
	// Output:
	// gpu.clocks_event_reasons=sw_power_cap
	// gpu.clocks_event_reasons_mask=0x4
	// gpu.sm_clock_mhz.max=2040
	// gpu.sm_clock_mhz.mean=2040
	// gpu.sm_clock_mhz.min=2040
	// gpu.telemetry.coverage=1
	// gpu.telemetry.period_ms=60000
	// gpu.telemetry.samples=1
	// gpu.temperature_c.max=58
	// gpu.temperature_c.mean=58
	// gpu.temperature_c.min=58
}

func ExampleStable() {
	arm := func(sm uint32) nvtelemetry.SpanWindow {
		// These summaries stand for measured arm windows with five readings.
		return nvtelemetry.SpanWindow{Samples: 5, Coverage: 1, SMClockMHz: nvtelemetry.FieldSummary{Samples: 5, Min: uint64(sm), Max: uint64(sm), Mean: float64(sm)}}
	}
	// ABBA: arm B ran 3% slower clocks than arm A.
	a, b := arm(2040), arm(1980)
	fmt.Println(nvtelemetry.Stable([]nvtelemetry.SpanWindow{a, b, b, a}, 0))
	fmt.Println(nvtelemetry.Stable([]nvtelemetry.SpanWindow{a, b, b, a}, 0.05))
	// Output:
	// sm clock spread 3.03% exceeds 2.00%: window 1 at 1980 MHz, window 0 at 2040 MHz
	// <nil>
}

func ExampleStepGroups() {
	clock := nvtelemetry.NewFakeClock(0, 0)
	m := nvtelemetry.NewMonitor(l4{sm: 2040}, nvtelemetry.MonitorConfig{Clock: clock, Period: time.Minute})
	defer m.Close()

	// Group 10 ms steps into windows of at least 30 ms.
	g := m.StepGroups(30 * time.Millisecond)
	for i := range 7 {
		clock.Advance(10 * time.Millisecond) // step i runs
		g.Step()
		if _, n, ok := g.Window(); ok {
			fmt.Printf("step %d closes a window of %d steps\n", i, n)
		}
	}
	// Output:
	// step 2 closes a window of 3 steps
	// step 5 closes a window of 3 steps
}
