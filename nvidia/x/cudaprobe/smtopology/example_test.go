package smtopology_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprobe/smtopology"
)

// A device of six SMs on which SMs 2 and 5 share the resource: the
// victim takes half again as long when the other interferes.
func Example() {
	var samples []smtopology.Sample
	for process := range 3 {
		for v := range 6 {
			for i := range 6 {
				x := 1000.0
				if v != i && (v == 2 || v == 5) && (i == 2 || i == 5) {
					x = 1500
				}
				for kind, ns := range map[string]float64{smtopology.ArmNull: 1000, smtopology.ArmInterfered: x, smtopology.ArmNull2: 1004} {
					samples = append(samples, smtopology.Sample{Level: "demo", Units: 6, Process: process, Victim: v, Interferer: i, Kind: kind, NS: ns})
				}
			}
		}
	}
	m := smtopology.Reduce(samples, "demo")
	spread, threshold := m.Threshold()
	fmt.Printf("null spread %.3f, threshold %.3f\n", spread, threshold)
	fmt.Println("sets:", smtopology.Sets(m.Units, m.Coupled(threshold)))
	// Output:
	// null spread 0.004, threshold 1.012
	// sets: [[2 5]]
}

func ExampleNextVictims() {
	// Rows for SMs 0 and 4 found the sets {0, 1} and {4, 5, 6}.
	covered := []int{0, 4, 0, 1, 4, 5, 6}
	fmt.Println(smtopology.NextVictims(8, covered, 2))
	// Output: [2 3]
}

func ExampleLaunches() {
	pairs, _ := smtopology.Rows(48, []int{0, 24})
	planned, bound := smtopology.Launches(len(pairs), 10)
	fmt.Printf("%d pairs: %d launches, at most %d\n", len(pairs), planned, bound)
	// Output: 96 pairs: 2900 launches, at most 8660
}
