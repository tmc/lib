package nvtelemetry

import (
	"sync"
	"time"
)

// Clock provides monotonic and wall-clock times.
type Clock interface {
	NowMonotonic() int64
	NowUnix() int64
}

// processStart defines the process-local epoch. In Go, time.Now() includes a monotonic clock
// reading; subsequent calls to time.Since(processStart) read runtime monotonic time and are
// immune to NTP wall-clock adjustments.
var processStart = time.Now()

// RealClock uses host system time with decoupled monotonic and wall-clock sources.
type RealClock struct{}

// NowMonotonic returns monotonic time in nanoseconds elapsed since process start.
// It uses Go runtime monotonic clocking and never steps with NTP adjustments.
func (RealClock) NowMonotonic() int64 {
	return time.Since(processStart).Nanoseconds()
}

// NowUnix returns host Unix time in nanoseconds (wall clock).
func (RealClock) NowUnix() int64 {
	return time.Now().UnixNano()
}

// FakeClock provides deterministic time control for reproducible testing.
type FakeClock struct {
	mu        sync.Mutex
	monotonic int64
	unix      int64
}

// NewFakeClock creates a FakeClock with initialized timestamps.
func NewFakeClock(startMono, startUnix int64) *FakeClock {
	return &FakeClock{
		monotonic: startMono,
		unix:      startUnix,
	}
}

// NowMonotonic returns the current fake monotonic time.
func (f *FakeClock) NowMonotonic() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.monotonic
}

// NowUnix returns the current fake Unix time.
func (f *FakeClock) NowUnix() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.unix
}

// Advance steps both monotonic and wall clocks forward by d.
func (f *FakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	nanos := d.Nanoseconds()
	f.monotonic += nanos
	f.unix += nanos
}

// StepWall simulates a wall-clock jump (e.g. NTP adjustment) without changing monotonic time.
func (f *FakeClock) StepWall(d time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.unix += d.Nanoseconds()
}
