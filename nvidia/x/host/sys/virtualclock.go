package sys

import (
	"sync/atomic"
	"time"
)

// A Clock is a virtual clock. It is safe for concurrent use: every read,
// from any goroutine, advances the one shared time.
type VirtualClock struct {
	step uint64
	now  atomic.Uint64
}

// New returns a clock at time zero that advances by step on each read.
// It panics if step is not positive, which is a programming error.
func NewVirtualClock(step time.Duration) *VirtualClock {
	if step <= 0 {
		panic("virtualclock: step must be positive")
	}
	return &VirtualClock{step: uint64(step)}
}

// Step returns the amount each read advances the clock.
func (c *VirtualClock) Step() time.Duration { return time.Duration(c.step) }

// Now advances the clock by its step and returns the new time in
// nanoseconds.
func (c *VirtualClock) Now() uint64 { return c.now.Add(c.step) }

// Advance moves the clock forward by d without counting as a read.
// Negative d is ignored: the clock never goes back.
func (c *VirtualClock) Advance(d time.Duration) {
	if d > 0 {
		c.now.Add(uint64(d))
	}
}

// Elapsed returns the clock's time without advancing it.
func (c *VirtualClock) Elapsed() time.Duration { return time.Duration(c.now.Load()) }

// Wall returns a function that reads the host's monotonic clock in
// nanoseconds since the call to Wall, for code that takes either clock.
func Wall() func() uint64 {
	base := time.Now()
	return func() uint64 { return uint64(time.Since(base)) }
}
