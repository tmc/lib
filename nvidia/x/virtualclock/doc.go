// Package virtualclock provides a clock that advances only when it is read,
// for testing bounded waits without depending on how fast the host runs.
//
// A [Clock] holds a time in nanoseconds. Each call to [Clock.Now] advances
// it by the clock's step and returns the new time, so a wait that polls
// until a deadline gives up after deadline/step polls, however loaded the
// host is. [Clock.Advance] moves it forward by a given amount, standing in
// for work that takes time. The zero step is not allowed: a clock that
// never advanced would turn every bounded wait into an unbounded one.
//
// cudahostemu's virtual clock, eg_emu_now_ns built with
// EG_EMU_CLOCK_STEP_NS, follows the same rule, so a host-side model and the
// emulated kernel it is checked against can time out on the same counts.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package virtualclock
