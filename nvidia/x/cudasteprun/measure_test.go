package cudasteprun_test

import (
	"math/rand/v2"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudasteprun"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

const us = time.Microsecond

func op(class string, d time.Duration, run func(mem []byte)) cudasteprun.Launch {
	return cudasteprun.Launch{Class: class, Args: []any{cudasteprun.SimOp{Duration: d, Run: run}}}
}

// simStep is three launches of 4, 3 and 2 µs in classes a, b, a, on a sim
// whose host calls cost more than the kernels, as tiny kernels do.
func simStep(t *testing.T) (*cudasteprun.Sim, *cudasteprun.Plan) {
	t.Helper()
	sim := cudasteprun.NewSim(8)
	sim.SubmitCost, sim.StampCost, sim.ReplayCost, sim.CopyCost = 10*us, 2*us, 15*us, 40*us
	plan, err := cudasteprun.NewPlan(sim, cudasteprun.Step{
		Launches: []cudasteprun.Launch{op("a", 4*us, nil), op("b", 3*us, nil), op("a", 2*us, nil)},
		Output:   cudasteprun.Buffer{Name: "out", Ptr: 0, Bytes: 8},
	})
	if err != nil {
		t.Fatal(err)
	}
	return sim, plan
}

func TestMeasureModes(t *testing.T) {
	_, plan := simStep(t)
	rep, err := plan.Measure(cudasteprun.Config{Steps: 2, Rounds: 6})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Launches != 3 || rep.Steps != 2 || rep.Rounds != 6 || rep.Warmup != 1 {
		t.Errorf("report header = %d launches, %d steps, %d rounds, %d warm-up", rep.Launches, rep.Steps, rep.Rounds, rep.Warmup)
	}
	// Worked by hand from the Sim's model; see the comment on each mode.
	tests := []struct {
		mode         cudasteprun.Mode
		device, wall time.Duration
	}{
		{cudasteprun.Queued, 62 * us, 64 * us},      // six submits, last kernel ends as its submit returns
		{cudasteprun.Read, 146 * us, 148 * us},      // plus two 40 µs copies and their waits
		{cudasteprun.Graph, 39 * us, 41 * us},       // two replays of 9 µs, 15 µs apart
		{cudasteprun.GraphRead, 130 * us, 132 * us}, // replay, wait, copy, twice
		{cudasteprun.Events, 72 * us, 74 * us},      // six submits and six stamps
	}
	if len(rep.Modes) != len(tests) {
		t.Fatalf("%d modes measured, want %d", len(rep.Modes), len(tests))
	}
	for _, tt := range tests {
		m := rep.Mode(tt.mode)
		if m == nil {
			t.Errorf("%v: not measured", tt.mode)
			continue
		}
		if m.Samples != 12 {
			t.Errorf("%v: %d samples, want 12 (6 rounds, twice each, warm-up excluded)", tt.mode, m.Samples)
		}
		if m.Device.Median != tt.device || m.Device.Min != tt.device || m.Device.Max != tt.device {
			t.Errorf("%v: device %v, want exactly %v", tt.mode, m.Device, tt.device)
		}
		if m.Wall.Median != tt.wall {
			t.Errorf("%v: wall median %v, want %v", tt.mode, m.Wall.Median, tt.wall)
		}
		if (m.Partition != nil) != (tt.mode == cudasteprun.Events) {
			t.Errorf("%v: partition present = %v", tt.mode, m.Partition != nil)
		}
		if tt.mode != cudasteprun.Events && (m.Unattributed == "" || len(m.Classes) != 0) {
			t.Errorf("%v: classes %v with reason %q; want none and a reason", tt.mode, m.Classes, m.Unattributed)
		}
	}
}

func TestEventsPartition(t *testing.T) {
	_, plan := simStep(t)
	rep, err := plan.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Queued, cudasteprun.Events}, Steps: 2, Rounds: 6})
	if err != nil {
		t.Fatal(err)
	}
	m := rep.Mode(cudasteprun.Events)
	p := m.Partition
	if p == nil {
		t.Fatal("no partition")
	}
	// Intervals are 14, 11, 11 µs per step: submit 10 + stamp 2, plus the
	// first launch's 2 µs wait behind the opening stamp.
	want := []cudasteprun.ClassTime{{Class: "a", Launches: 4, Time: 50 * us}, {Class: "b", Launches: 2, Time: 22 * us}}
	if len(p.Classes) != len(want) {
		t.Fatalf("classes = %v, want %v", p.Classes, want)
	}
	for i, c := range p.Classes {
		if c != want[i] {
			t.Errorf("class %d = %+v, want %+v", i, c, want[i])
		}
	}
	if p.Span != 72*us || p.Unattributed != 0 || p.Sum() != p.Span {
		t.Errorf("span %v, unattributed %v, sum %v; want 72µs, 0, 72µs", p.Span, p.Unattributed, p.Sum())
	}
	if len(m.Classes) != 2 || m.Classes[0].Time.Median != 50*us || m.Classes[1].Time.Median != 22*us {
		t.Errorf("class stats = %+v", m.Classes)
	}

	// The stamps are not free, and the report says what they cost.
	if len(rep.Comparisons) != 1 {
		t.Fatalf("comparisons = %+v, want events against queued", rep.Comparisons)
	}
	c := rep.Comparisons[0]
	v := c.Verdict
	if c.Base != cudasteprun.Queued || c.Mode != cudasteprun.Events || c.Diff != 10*us ||
		v.Losses != 6 || v.Wins != 0 || v.AA != 6 || v.Floor != 0 || v.Outcome != pairedtiming.Slower {
		t.Errorf("events against queued = %+v, want +10µs in 6 of 6 rounds, SLOWER over a zero floor", c)
	}
	if rep.Controls != 2 {
		t.Errorf("controls = %d samples a round, want 2", rep.Controls)
	}
}

// eventLog is a Device that returns stamp differences with a remainder the
// per-launch intervals do not account for, as rounding in a real clock does.
type eventLog struct {
	*cudasteprun.Sim
	extra time.Duration
}

func (e eventLog) Elapsed(from, to int) (time.Duration, error) {
	d, err := e.Sim.Elapsed(from, to)
	if to-from > 1 {
		d += e.extra
	}
	return d, err
}

func TestPartitionRemainder(t *testing.T) {
	for _, extra := range []time.Duration{3 * time.Nanosecond, -3 * time.Nanosecond} {
		sim := cudasteprun.NewSim(8)
		sim.SubmitCost = 10 * us
		plan, err := cudasteprun.NewPlan(eventLog{sim, extra}, cudasteprun.Step{
			Launches: []cudasteprun.Launch{op("a", 4*us, nil), op("b", 3*us, nil)},
		})
		if err != nil {
			t.Fatal(err)
		}
		rep, err := plan.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Events}, Rounds: 2})
		if err != nil {
			t.Fatal(err)
		}
		p := rep.Mode(cudasteprun.Events).Partition
		if p.Unattributed != extra || p.Sum() != p.Span {
			t.Errorf("extra %v: unattributed %v, sum %v, span %v; the parts must sum to the span", extra, p.Unattributed, p.Sum(), p.Span)
		}
	}
}

// TestLinearDriftCancels checks the interleaving: when every host call gets
// slower at a steady rate, two modes that cost the same must compare equal.
// Run in a fixed order, the mode that goes second would look slower.
func TestLinearDriftCancels(t *testing.T) {
	sim := cudasteprun.NewSim(8)
	sim.SubmitCost = 10 * us
	drift := func([]byte) { sim.SubmitCost += time.Nanosecond }
	plan, err := cudasteprun.NewPlan(sim, cudasteprun.Step{
		Launches: []cudasteprun.Launch{op("a", 1, drift), op("a", 1, drift), op("a", 1, drift)},
	})
	if err != nil {
		t.Fatal(err)
	}
	// With free stamps, Events costs exactly what Queued does.
	rep, err := plan.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Queued, cudasteprun.Events}, Rounds: 8})
	if err != nil {
		t.Fatal(err)
	}
	q, e := rep.Mode(cudasteprun.Queued), rep.Mode(cudasteprun.Events)
	if q.Device.Max == q.Device.Min {
		t.Fatal("no drift: the test does not exercise the interleaving")
	}
	c := rep.Comparisons[0]
	if v := c.Verdict; c.Diff != 0 || v.Wins != 0 || v.Losses != 0 || v.Floor != 0 || v.Outcome != pairedtiming.NoClaim {
		t.Errorf("drifting equal modes compare as %+v (queued %v, events %v); want no difference", c, q.Device, e.Device)
	}
}

// TestNoiseIsNotAWinner gives one mode a real but small advantage under noise
// that is larger, and requires the comparison to decline to name a winner.
func TestNoiseIsNotAWinner(t *testing.T) {
	sim := cudasteprun.NewSim(8)
	rng := rand.New(rand.NewPCG(1, 2))
	noise := func([]byte) { sim.SubmitCost = 10*us + time.Duration(rng.IntN(4000))*time.Nanosecond }
	sim.SubmitCost, sim.StampCost = 10*us, 20*time.Nanosecond
	plan, err := cudasteprun.NewPlan(sim, cudasteprun.Step{
		Launches: []cudasteprun.Launch{op("a", 1, noise), op("a", 1, noise), op("a", 1, noise)},
	})
	if err != nil {
		t.Fatal(err)
	}
	rep, err := plan.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Queued, cudasteprun.Events}, Rounds: 10})
	if err != nil {
		t.Fatal(err)
	}
	c := rep.Comparisons[0]
	if v := c.Verdict; v.Outcome != pairedtiming.NoClaim || v.Reason == "" {
		t.Errorf("comparison %+v makes a claim; a 60 ns effect under microseconds of noise must not", c)
	} else if v.Floor <= 0 {
		t.Errorf("control floor is %v: the test does not exercise the rule", v.Floor)
	}
	var b strings.Builder
	if err := rep.WriteText(&b); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "NO_CLAIM") || !strings.Contains(b.String(), "neither mode is shown faster") {
		t.Errorf("report does not decline to name a winner:\n%s", b.String())
	}
}

func TestMeasureErrors(t *testing.T) {
	sim := cudasteprun.NewSim(8)
	plan, err := cudasteprun.NewPlan(sim, cudasteprun.Step{Launches: []cudasteprun.Launch{op("a", us, nil)}})
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		cfg  cudasteprun.Config
		want string
	}{
		{"read without output", cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Read}}, "needs the step's output"},
		{"duplicate", cudasteprun.Config{Modes: []cudasteprun.Mode{cudasteprun.Queued, cudasteprun.Queued}}, "listed twice"},
		{"unknown", cudasteprun.Config{Modes: []cudasteprun.Mode{42}}, "unknown mode"},
	}
	for _, tt := range tests {
		if _, err := plan.Measure(tt.cfg); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	// Without an output the default leaves the reading modes out.
	rep, err := plan.Measure(cudasteprun.Config{Rounds: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Modes) != 3 || rep.Mode(cudasteprun.Read) != nil {
		t.Errorf("default modes without an output = %d modes", len(rep.Modes))
	}
}
