package mega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExamplePolicyFor() {
	chain, _ := taskgraph.New([]taskgraph.Task{
		{ID: "load", Rank: 0, Scope: taskgraph.ScopeDevice},
		{ID: "scale", Deps: []string{"load"}, Rank: 1, Scope: taskgraph.ScopeDevice},
	})
	heads, _ := taskgraph.New([]taskgraph.Task{
		{ID: "head0", Rank: 0, Scope: taskgraph.ScopeDevice},
		{ID: "head1", Rank: 0, Scope: taskgraph.ScopeDevice},
	})
	for _, g := range []taskgraph.Graph{chain, heads, {}} {
		p, err := mega.PolicyFor(g)
		if err != nil {
			fmt.Println("refused:", err)
			continue
		}
		fmt.Println(p)
	}
	// Output:
	// wave
	// counted
	// refused: graph has no tasks to choose a policy for
}

func ExampleAdmissionFromOccupancy() {
	a, err := mega.AdmissionFromOccupancy(mega.Occupancy{
		BlocksPerMultiprocessor: 2,
		Multiprocessors:         48,
		WorkerThreads:           128,
		SharedBytes:             1024,
	})
	fmt.Println(a.ResidentCTAs, err)

	_, err = mega.AdmissionFromOccupancy(mega.Occupancy{Multiprocessors: 48, WorkerThreads: 128, SharedBytes: 1024})
	fmt.Println(err)
	// Output:
	// 96 <nil>
	// occupancy blocks per multiprocessor is zero: unmeasured, or the worker does not fit
}
