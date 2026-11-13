package cudamega_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

// Work items go to the queue of the locality domain holding their data,
// as cudamem.LocalityDomain reports it; an item whose data lies in no
// domain (-1) goes to the shorter queue.
func ExamplePlanLocalityQueues() {
	home := []int{0, 1, 1, 0, -1, 1}
	q, err := cudamega.PlanLocalityQueues(2, home, true)
	if err != nil {
		log.Fatal(err)
	}
	for d := range q.Domains {
		fmt.Printf("domain %d: items %v\n", d, q.Items[q.Starts[d]:q.Starts[d+1]])
	}
	// Output:
	// domain 0: items [0 3 4]
	// domain 1: items [1 2 5]
}
