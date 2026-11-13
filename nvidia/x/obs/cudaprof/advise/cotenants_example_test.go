package advise_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func ExampleReport_AddCotenants() {
	report := &advise.Report{Items: []advise.Item{{Rule: "capture-idle", Finding: "The device was idle for 60% of the captured span."}}}
	report.AddCotenants(cudaprof.Cotenants{
		State:  cudaprof.CotenantsPresent,
		Window: cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 0, End: 10_000_000},
		Processes: []cudaprof.Cotenant{
			{Process: cudaprof.Process{PID: 4242}, GPU: "GPU-a", First: 2_000_000, Last: 8_000_000, Samples: 3},
		},
	})
	fmt.Println(report.Cotenants.State)
	for _, s := range strings.SplitAfter(report.Items[0].Finding, ". ") {
		fmt.Println(strings.TrimSpace(s))
	}
	// Output:
	// present
	// The device was idle for 60% of the captured span.
	// Another compute process was resident on this GPU during the capture: pid 4242 on GPU-a, sampled resident from 2.000 ms to 8.000 ms of the capture window.
	// Without MPS its time slices are recorded here as idle, so this capture cannot tell that process's share of the idle from this one's.
}
