package nvtelemetry

import (
	"testing"
	"time"
)

// TestStepGroups runs 10 ms steps against a 20 ms sampling period: a
// window closes only once the group spans five periods, covers every
// step since the last one, and holds samples, which a single step's
// window does not.
func TestStepGroups(t *testing.T) {
	clock := NewFakeClock(0, 0)
	m := newMonitor(newFakeDevice(), MonitorConfig{Clock: clock}, manualTicker(nil))
	defer m.Close()
	g := m.StepGroups(0)

	const step = 10 * time.Millisecond
	var closed []int // the steps each window covered
	var empty int    // single-step windows with no sample
	for i := range 25 {
		start := m.Now()
		if i%2 == 1 {
			// One sample every 20 ms, 3 ms into every other step.
			clock.Advance(3 * time.Millisecond)
			m.sampleOnce()
			clock.Advance(step - 3*time.Millisecond)
		} else {
			clock.Advance(step)
		}
		if m.Window(start, m.Now()).Unavailable != "" {
			empty++
		}
		g.Step()
		w, n, ok := g.Window()
		if !ok {
			continue
		}
		closed = append(closed, n)
		if w.Samples == 0 || w.Unavailable != "" {
			t.Errorf("window %d: %d samples, unavailable %q", len(closed), w.Samples, w.Unavailable)
		}
		if got, want := time.Duration(w.End-w.Start), time.Duration(n)*step; got != want {
			t.Errorf("window %d spans %v, want %v for %d steps", len(closed), got, want, n)
		}
	}
	if want := []int{10, 10}; len(closed) != len(want) || closed[0] != want[0] || closed[1] != want[1] {
		t.Errorf("windows covered %v steps, want %v", closed, want)
	}
	if empty == 0 {
		t.Errorf("no single-step window was empty; the test no longer shows why steps are grouped")
	}
	if _, _, ok := g.Window(); ok {
		t.Errorf("Window closed a group of 5 steps (50 ms), under the 100 ms minimum")
	}
}

// TestStepGroupsNoSteps checks that time alone does not close a group.
func TestStepGroupsNoSteps(t *testing.T) {
	clock := NewFakeClock(0, 0)
	m := newMonitor(newFakeDevice(), MonitorConfig{Clock: clock}, manualTicker(nil))
	defer m.Close()
	g := m.StepGroups(time.Millisecond)
	clock.Advance(time.Second)
	if _, _, ok := g.Window(); ok {
		t.Fatal("Window closed a group with no steps")
	}
}
