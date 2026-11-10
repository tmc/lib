// Package clocktest provides a synthetic host and device clock for testing
// code that maps GPU timestamps onto host time.
//
// A [Clock] derives three readings from one true time t, in nanoseconds:
// CLOCK_MONOTONIC_RAW, which is the reference; CLOCK_MONOTONIC, which NTP
// slews against it; and a device clock such as %globaltimer, which runs at
// its own oscillator's rate and ticks in a fixed quantum. The monotonic slew
// combines a constant frequency correction, a decaying offset slew and rate
// steps, the shapes Linux's NTP discipline produces. CLOCK_MONOTONIC never
// steps in phase, so neither does Clock.
//
// Tests compose readings themselves, for example a calibration bracket:
//
//	c := clocktest.Clock{SlewPPM: -90, TickNs: 32}
//	before, tick, after := c.Mono(t), c.Device(t+3_300), c.Mono(t+6_600)
package clocktest
