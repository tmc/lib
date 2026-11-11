// Package dutycycle is a positive control for device-wide utilization
// counters: a tensor-core kernel whose busy fraction is set by the caller,
// and a check that a counter reading tracks it.
//
// [Source] defines duty_mma, which keeps every resident warp issuing
// mma.sync for the first Busy nanoseconds of each Period of %globaltimer
// and sleeps for the rest, until Window has passed. Periods are aligned
// across the whole grid, so the device is busy for the fraction
// [Schedule.Fraction] of any interval that spans many periods.
//
// [Check] is the assertion. It normalizes each reading by the reading at
// fraction 1, and fails unless every point reads its set fraction within a
// tolerance and an idle device reads near zero. A counter that reports how
// long a range was open, rather than how long the tensor pipes worked,
// reads the same at every fraction and fails; so does one that reads
// nonzero with no kernel resident. The warps stay resident through the
// sleep, so occupancy-style counters (sm__cycles_active, warps active)
// are expected to read near 1 at every fraction: they measure residency,
// not work, and this control tells the two apart.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package dutycycle
