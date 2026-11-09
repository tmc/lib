package nvtelemetry

import (
	"sync"
	"time"
)

// DefaultGroupPeriods is the shortest window, in sampling periods, a
// [StepGroups] with no minimum of its own closes.
const DefaultGroupPeriods = 5

// StepGroups gathers a run's consecutive steps into telemetry windows
// long enough to hold samples. A 10 ms decode step is shorter than the
// default 20 ms sampling period, so the window of one step usually holds
// no sample; a window of several steps holds some. It is safe for
// concurrent use.
type StepGroups struct {
	m   *Monitor
	min int64

	mu    sync.Mutex
	start int64
	steps int
}

// StepGroups returns step groups whose first group starts now and whose
// windows span at least min. A min of zero means [DefaultGroupPeriods]
// sampling periods.
func (m *Monitor) StepGroups(min time.Duration) *StepGroups {
	if min <= 0 {
		min = DefaultGroupPeriods * m.period
	}
	return &StepGroups{m: m, min: int64(min), start: m.Now()}
}

// Step counts one step that ended now.
func (g *StepGroups) Step() {
	g.mu.Lock()
	g.steps++
	g.mu.Unlock()
}

// Window returns the window of the steps counted since the group began,
// and how many there were, if they span at least the minimum; it then
// begins the next group. Otherwise it reports false and the group goes
// on. A caller asks at the end of a step whose span is to carry the
// window, so the window ends with that step.
func (g *StepGroups) Window() (w SpanWindow, steps int, ok bool) {
	now := g.m.Now()
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.steps == 0 || now-g.start < g.min {
		return SpanWindow{}, 0, false
	}
	w, steps = g.m.Window(g.start, now), g.steps
	g.start, g.steps = now, 0
	return w, steps, true
}
