package rankgroup

import "time"

// Submission is a host launch API interval, including argument preparation and
// context selection. End means submission returned, not device completion or
// data readiness. Start and End retain Go's monotonic time component.
type Submission struct {
	Rank, Device int
	Start, End   time.Time
	Err          error
}

// SetObserver installs an optional synchronous launch observer, or disables it
// with nil. The observer must not reenter g. For a valid rank it runs on success and failure and
// adds no synchronization. Callers attach their own step and operation identity
// and retain a host-to-Unix clock mapping before exporting timestamps.
func (g *Group) SetObserver(fn func(Submission)) { g.observer = fn }
