package mega_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestEmitterTargetFloorContract(t *testing.T) {
	grid := mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 1}
	operations := map[string]mega.Operation{"x": {Kind: mega.Add, Scalar: 1}}
	for _, tc := range []struct {
		name  string
		scope taskgraph.Scope
	}{
		{name: "device", scope: taskgraph.ScopeDevice},
		{name: "system", scope: taskgraph.ScopeSystem},
	} {
		graph, err := taskgraph.New([]taskgraph.Task{{ID: "x", Rank: 0, Scope: tc.scope}})
		if err != nil {
			t.Fatal(err)
		}
		t.Run(tc.name, func(t *testing.T) {
			for _, target := range []mega.Target{mega.SM80, mega.SM90, "sm_100", mega.SM121a, "sm_130"} {
				if _, err := mega.NewProgram(graph, operations, grid, target); err != nil {
					t.Errorf("target %s: %v", target, err)
				}
			}
			for _, tc := range []struct {
				target mega.Target
				want   string
			}{
				{target: "sm_70", want: "predates emitter floor sm_80"},
				{target: "turing", want: "not spelled sm_"},
				{target: "sm_90A", want: "unrecognized suffix"},
			} {
				_, err := mega.NewProgram(graph, operations, grid, tc.target)
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Errorf("target %s: error %v, want %q", tc.target, err, tc.want)
				}
			}
		})
	}
}
