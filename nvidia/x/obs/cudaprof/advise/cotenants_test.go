package advise

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestAddCotenants(t *testing.T) {
	window := cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 1_000_000, End: 3_000_000}
	neighbour := cudaprof.Cotenant{Process: cudaprof.Process{PID: 4242}, GPU: "GPU-a", First: 1_500_000, Last: 2_000_000, Samples: 2, Executable: "/opt/neighbour"}
	for _, tt := range []struct {
		name      string
		cotenants cudaprof.Cotenants
		noted     bool
	}{
		{"present", cudaprof.Cotenants{State: cudaprof.CotenantsPresent, Window: window, Processes: []cudaprof.Cotenant{neighbour}}, true},
		{"present before the window", cudaprof.Cotenants{State: cudaprof.CotenantsPresent, Window: window, Processes: []cudaprof.Cotenant{{Process: cudaprof.Process{PID: 7}, GPU: "GPU-a", First: 10, Last: 20}}}, false},
		{"none", cudaprof.Cotenants{State: cudaprof.CotenantsNone, Window: window}, false},
		{"unknown", cudaprof.Cotenants{State: cudaprof.CotenantsUnknown, Window: window, Reasons: []string{"ownership ancestry unresolved or unsupported"}}, false},
		{"unknown listing a process", cudaprof.Cotenants{State: cudaprof.CotenantsUnknown, Window: window, Processes: []cudaprof.Cotenant{neighbour}}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := &Report{Items: []Item{
				{Rule: "capture-idle", Finding: "idle.", ActionableRecommendation: "batch."},
				{Rule: "host-dispatch", Finding: "dispatch.", ActionableRecommendation: "graph."},
				{Rule: "idle-base", Finding: "base idle.", ActionableRecommendation: "sync."},
				{Rule: "iteration-idle", Finding: "every iteration: idle.", ActionableRecommendation: "overlap."},
				{Rule: "spill", Finding: "spills.", ActionableRecommendation: "registers."},
			}}
			r.AddCotenants(tt.cotenants)
			if r.Cotenants == nil || r.Cotenants.State != tt.cotenants.State {
				t.Fatalf("report cotenants = %+v", r.Cotenants)
			}
			for _, item := range r.Items {
				noted := strings.Contains(item.Finding, "pid 4242 (/opt/neighbour) on GPU-a, sampled resident from 0.500 ms to 1.000 ms of the capture window")
				recommended := strings.HasPrefix(item.ActionableRecommendation, "Re-capture with the GPU to this process alone")
				want := tt.noted && idleRules[item.Rule]
				if noted != want || recommended != want {
					t.Errorf("%s: noted %v, recommended %v, want %v:\n%s\n%s", item.Rule, noted, recommended, want, item.Finding, item.ActionableRecommendation)
				}
			}
		})
	}
}
