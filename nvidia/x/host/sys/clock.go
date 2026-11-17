package sys

import (
	"math"
	"slices"
)

// Clock is a synthetic CLOCK_MONOTONIC_RAW, CLOCK_MONOTONIC and device
// clock. Its methods take the true time t in nanoseconds from the clock's
// origin, which may be negative, and are pure functions of it.
//
// The zero Clock is usable: all three clocks read t.
type TestClock struct {
	// RawBase, MonoBase and DeviceBase are the readings at t = 0.
	RawBase, MonoBase, DeviceBase uint64

	// SlewPPM is CLOCK_MONOTONIC's constant rate offset from the raw
	// clock in parts per million, such as an NTP frequency correction.
	SlewPPM float64

	// DecayPPM is a further rate offset at t = 0 that decays as
	// exp(-t/DecayTauNs), as the kernel slews out a pending NTP offset.
	// It applies only when DecayTauNs > 0.
	DecayPPM   float64
	DecayTauNs float64

	// Steps change CLOCK_MONOTONIC's rate offset at given times, as an
	// NTP frequency update does.
	Steps []RateStep

	// DevicePPM is the device clock's rate offset from the raw clock.
	DevicePPM float64

	// TickNs is the device clock's quantum: readings are rounded down to
	// a multiple of it. When 0, readings are not quantized.
	TickNs uint64
}

// A RateStep adds PPM to CLOCK_MONOTONIC's rate offset from AtNs on.
type RateStep struct {
	AtNs int64
	PPM  float64
}

// Raw returns the CLOCK_MONOTONIC_RAW reading at t.
func (c TestClock) Raw(t int64) uint64 {
	return uint64(int64(c.RawBase) + t)
}

// Mono returns the CLOCK_MONOTONIC reading at t: MonoBase plus t plus the
// integral of the rate offset from 0 to t, rounded to the nearest
// nanosecond.
func (c TestClock) Mono(t int64) uint64 {
	x := float64(t)
	slewed := c.SlewPPM * x
	if c.DecayTauNs > 0 {
		slewed += c.DecayPPM * c.DecayTauNs * (1 - math.Exp(-x/c.DecayTauNs))
	}
	for _, s := range c.Steps {
		slewed += s.PPM * float64(after(s.AtNs, t))
	}
	return uint64(int64(c.MonoBase) + t + int64(math.Round(slewed*1e-6)))
}

// after returns the signed length of the part of the interval between 0 and
// t that lies after at: positive for t > 0, negative for t < 0.
func after(at, t int64) int64 {
	if t >= 0 {
		return max(0, t-max(at, 0))
	}
	return -max(0, -max(at, t))
}

// Device returns the device clock reading at t, rounded down to TickNs.
func (c TestClock) Device(t int64) uint64 {
	d := uint64(int64(c.DeviceBase) + t + int64(math.Round(float64(t)*c.DevicePPM*1e-6)))
	if c.TickNs > 1 {
		d -= d % c.TickNs
	}
	return d
}

// SlewAt returns CLOCK_MONOTONIC's rate offset from the raw clock at t, in
// parts per million.
func (c TestClock) SlewAt(t int64) float64 {
	ppm := c.SlewPPM
	if c.DecayTauNs > 0 {
		ppm += c.DecayPPM * math.Exp(-float64(t)/c.DecayTauNs)
	}
	for _, s := range c.Steps {
		if t > s.AtNs {
			ppm += s.PPM
		}
	}
	return ppm
}

// WithStep returns a copy of c with a rate step of ppm at atNs added.
func (c TestClock) WithStep(atNs int64, ppm float64) TestClock {
	c.Steps = append(slices.Clone(c.Steps), RateStep{AtNs: atNs, PPM: ppm})
	return c
}
