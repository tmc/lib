package cudasteprun_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasteprun"
)

func TestNewPlanRefuses(t *testing.T) {
	x := int32(1)
	tests := []struct {
		name string
		step cudasteprun.Step
		want string
	}{
		{"empty", cudasteprun.Step{}, "no launches"},
		{"no class", cudasteprun.Step{Launches: []cudasteprun.Launch{{Args: []any{int32(1)}}}}, "no class"},
		{"pointer", cudasteprun.Step{Launches: []cudasteprun.Launch{{Class: "a", Args: []any{&x}}}}, "Go pointer"},
		{"nil", cudasteprun.Step{Launches: []cudasteprun.Launch{{Class: "a", Args: []any{nil}}}}, "is nil"},
	}
	for _, tt := range tests {
		if _, err := cudasteprun.NewPlan(cudasteprun.NewSim(1), tt.step); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	if _, err := cudasteprun.NewPlan(nil, cudasteprun.Step{}); err == nil {
		t.Error("nil device accepted")
	}
}

func set(v byte) cudasteprun.Launch {
	return op("set", us, func(mem []byte) { mem[0] = v })
}

// once runs the step one time in mode m and returns the byte it wrote.
func once(t *testing.T, sim *cudasteprun.Sim, plan *cudasteprun.Plan, m cudasteprun.Mode) byte {
	t.Helper()
	sim.Mem[0] = 0
	if _, err := plan.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{m}, Rounds: 1, Warmup: -1}); err != nil {
		t.Fatal(err)
	}
	return sim.Mem[0]
}

// TestArgumentsChangeOnlyThroughSetArgs is the stale-argument rule: a graph
// replays what it was built with, so a plan must not let the direct modes
// and the graph modes run different arguments.
func TestArgumentsChangeOnlyThroughSetArgs(t *testing.T) {
	modes := []cudasteprun.Mode{cudasteprun.Queued, cudasteprun.Graph}
	sim := cudasteprun.NewSim(1)
	step := cudasteprun.Step{Launches: []cudasteprun.Launch{set(1)}}
	plan, err := cudasteprun.NewPlan(sim, step)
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
	step.Launches[0].Args[0] = set(2).Args[0]
	step.Launches[0] = set(3)
	for _, m := range modes {
		if got := once(t, sim, plan, m); got != 1 {
			t.Errorf("after the caller changed its own step, %v wrote %d, want 1", m, got)
		}
	}

	// SetArgs reaches every mode, including the graph already built.
	if err := plan.SetArgs(0, set(7).Args...); err != nil {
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
	if err := plan.SetArgs(1, set(1).Args...); err == nil {
		t.Error("SetArgs out of range accepted")
	}
	if got := once(t, sim, plan, cudasteprun.Graph); got != 7 {
		t.Errorf("a refused SetArgs changed the graph: wrote %d", got)
	}
}
