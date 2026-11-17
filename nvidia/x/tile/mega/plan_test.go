package mega_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestNewPlanRefuses(t *testing.T) {
	x := int32(1)
	tests := []struct {
		name string
		step mega.LaunchStep
		want string
	}{
		{"empty", mega.LaunchStep{}, "no launches"},
		{"no class", mega.LaunchStep{Launches: []mega.Launch{{Args: []any{int32(1)}}}}, "no class"},
		{"pointer", mega.LaunchStep{Launches: []mega.Launch{{Class: "a", Args: []any{&x}}}}, "Go pointer"},
		{"nil", mega.LaunchStep{Launches: []mega.Launch{{Class: "a", Args: []any{nil}}}}, "is nil"},
	}
	for _, tt := range tests {
		if _, err := mega.NewPlan(mega.NewSim(1), tt.step); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	if _, err := mega.NewPlan(nil, mega.LaunchStep{}); err == nil {
		t.Error("nil device accepted")
	}
}

func setByte(v byte) mega.Launch {
	return op("set", us, func(mem []byte) { mem[0] = v })
}

// once runs the step one time in mode m and returns the byte it wrote.
func once(t *testing.T, sim *mega.Sim, plan *mega.Plan, m mega.Mode) byte {
	t.Helper()
	sim.Mem[0] = 0
	if _, err := plan.Measure(mega.Config{Modes: []mega.Mode{m}, Rounds: 1, Warmup: -1}); err != nil {
		t.Fatal(err)
	}
	return sim.Mem[0]
}

// TestArgumentsChangeOnlyThroughSetArgs is the stale-argument rule: a graph
// replays what it was built with, so a plan must not let the direct modes
// and the graph modes run different arguments.
func TestArgumentsChangeOnlyThroughSetArgs(t *testing.T) {
	modes := []mega.Mode{mega.Queued, mega.Graph}
	sim := mega.NewSim(1)
	step := mega.LaunchStep{Launches: []mega.Launch{setByte(1)}}
	plan, err := mega.NewPlan(sim, step)
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	for _, m := range modes {
		if got := once(t, sim, plan, m); got != 1 {
			t.Errorf("%v wrote %d, want 1", m, got)
		}
	}

	// Writing to the caller's step after NewPlan reaches no mode.
	step.Launches[0].Args[0] = setByte(2).Args[0]
	step.Launches[0] = setByte(3)
	for _, m := range modes {
		if got := once(t, sim, plan, m); got != 1 {
			t.Errorf("after the caller changed its own step, %v wrote %d, want 1", m, got)
		}
	}

	// SetArgs reaches every mode, including the graph already built.
	if err := plan.SetArgs(0, setByte(7).Args...); err != nil {
		t.Fatal(err)
	}
	for _, m := range modes {
		if got := once(t, sim, plan, m); got != 7 {
			t.Errorf("after SetArgs, %v wrote %d, want 7", m, got)
		}
	}

	x := 1
	if err := plan.SetArgs(0, &x); err == nil || !strings.Contains(err.Error(), "Go pointer") {
		t.Errorf("SetArgs with a pointer: err = %v", err)
	}
	if err := plan.SetArgs(1, setByte(1).Args...); err == nil {
		t.Error("SetArgs out of range accepted")
	}
	if got := once(t, sim, plan, mega.Graph); got != 7 {
		t.Errorf("a refused SetArgs changed the graph: wrote %d", got)
	}
}
