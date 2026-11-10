package clocktest_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/clocktest"
)

// rate returns the rate offset in ppm of f against true time over [t0, t1].
func rate(f func(int64) uint64, t0, t1 int64) float64 {
	return (float64(int64(f(t1)-f(t0)))/float64(t1-t0) - 1) * 1e6
}

func TestClockRates(t *testing.T) {
	const s = 1_000_000_000
	decay := clocktest.Clock{SlewPPM: -60, DecayPPM: -30, DecayTauNs: 256 * s}
	tests := []struct {
		name   string
		c      clocktest.Clock
		t0, t1 int64
		mono   float64 // CLOCK_MONOTONIC rate offset over [t0, t1]
		device float64 // device rate offset over [t0, t1]
	}{
		{"zero", clocktest.Clock{}, 0, 10 * s, 0, 0},
		{"constant_slew", clocktest.Clock{SlewPPM: -90}, 0, 10 * s, -90, 0},
		{"constant_slew_before_origin", clocktest.Clock{SlewPPM: -90}, -10 * s, -s, -90, 0},
		{"device_oscillator", clocktest.Clock{DevicePPM: 20}, 0, 10 * s, 0, 20},
		// The mean of -30 exp(-t/256 s) over the first 10 s.
		{"decay_start", decay, 0, 10 * s, -60 - 30*256/10*(1-math.Exp(-10.0/256)), 0},
		{"decay_late", decay, 1000 * s, 1010 * s, -60 - 30*256/10*(math.Exp(-1000.0/256)-math.Exp(-1010.0/256)), 0},
		{"before_step", clocktest.Clock{SlewPPM: -90}.WithStep(5*s, 70), 0, 5 * s, -90, 0},
		{"after_step", clocktest.Clock{SlewPPM: -90}.WithStep(5*s, 70), 6 * s, 16 * s, -20, 0},
		{"across_step", clocktest.Clock{SlewPPM: -90}.WithStep(5*s, 70), 0, 10 * s, -55, 0},
		{"step_before_origin", clocktest.Clock{}.WithStep(-5*s, 40), -10 * s, 0, 20, 0},
		{"two_steps", clocktest.Clock{}.WithStep(s, 10).WithStep(2*s, -30), 3 * s, 13 * s, -20, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := rate(tt.c.Mono, tt.t0, tt.t1); math.Abs(got-tt.mono) > 0.001 {
				t.Errorf("Mono rate = %.4f ppm, want %.4f", got, tt.mono)
			}
			if got := rate(tt.c.Device, tt.t0, tt.t1); math.Abs(got-tt.device) > 0.001 {
				t.Errorf("Device rate = %.4f ppm, want %.4f", got, tt.device)
			}
			if got := rate(tt.c.Raw, tt.t0, tt.t1); got != 0 {
				t.Errorf("Raw rate = %.4f ppm, want 0", got)
			}
		})
	}
}

func TestClockBases(t *testing.T) {
	c := clocktest.Clock{RawBase: 100, MonoBase: 200, DeviceBase: 300, SlewPPM: -90, DevicePPM: 5}
	if c.Raw(0) != 100 || c.Mono(0) != 200 || c.Device(0) != 300 {
		t.Fatalf("readings at 0 = %d, %d, %d, want 100, 200, 300", c.Raw(0), c.Mono(0), c.Device(0))
	}
	if got := c.Raw(-50); got != 50 {
		t.Fatalf("Raw(-50) = %d, want 50", got)
	}
}

func TestClockTick(t *testing.T) {
	c := clocktest.Clock{DeviceBase: 1_000_000, TickNs: 32}
	for _, tt := range []struct{ t, want int64 }{{0, 1_000_000}, {31, 1_000_000}, {32, 1_000_032}, {-1, 999_968}} {
		if got := c.Device(tt.t); got != uint64(tt.want) {
			t.Errorf("Device(%d) = %d, want %d", tt.t, got, tt.want)
		}
	}
}

func TestClockSlewAt(t *testing.T) {
	const s = 1_000_000_000
	c := clocktest.Clock{SlewPPM: -60, DecayPPM: -30, DecayTauNs: 256 * s}.WithStep(10*s, 70)
	for _, tt := range []struct {
		t    int64
		want float64
	}{
		{0, -90},
		{256 * s, -60 - 30/math.E + 70},
		{10 * s, -60 - 30*math.Exp(-10.0/256)},
	} {
		if got := c.SlewAt(tt.t); math.Abs(got-tt.want) > 1e-9 {
			t.Errorf("SlewAt(%d) = %.6f, want %.6f", tt.t, got, tt.want)
		}
	}
	// The instantaneous rate agrees with Mono over a short interval.
	if got, want := rate(c.Mono, 100*s, 100*s+10_000_000), c.SlewAt(100*s); math.Abs(got-want) > 0.01 {
		t.Errorf("Mono rate at 100 s = %.4f ppm, SlewAt = %.4f", got, want)
	}
}

func TestClockWithStepCopies(t *testing.T) {
	// Spare capacity, so an append that aliased would be seen.
	base := clocktest.Clock{Steps: append(make([]clocktest.RateStep, 0, 4), clocktest.RateStep{AtNs: 1, PPM: 10})}
	a, b := base.WithStep(2, 20), base.WithStep(3, 30)
	if len(base.Steps) != 1 || a.Steps[1].PPM != 20 || b.Steps[1].PPM != 30 {
		t.Fatalf("WithStep shares steps: base %v, a %v, b %v", base.Steps, a.Steps, b.Steps)
	}
}
