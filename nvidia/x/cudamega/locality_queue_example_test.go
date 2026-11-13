package cudamega_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

// Work items go to the queue of the locality domain holding their data,
// as cudamem.LocalityDomain reports it. An item whose data lies in no
// domain goes to the shorter queue, and a best-effort item to the queue
// that supplemental SMs take first.
func ExamplePlanLocalityQueues() {
	home := []int{0, 1, 1, 0, cudamega.AnyDomain, cudamega.BestEffort, 1}
	q, err := cudamega.PlanLocalityQueues(2, home, true)
	if err != nil {
		log.Fatal(err)
	}
	for d := range q.Domains {
		fmt.Printf("domain %d: items %v\n", d, q.Items[q.Starts[d]:q.Starts[d+1]])
	}
	fmt.Printf("best effort: items %v\n", q.Items[q.Starts[q.Domains]:])
	// Output:
	// domain 0: items [0 3 4]
	// domain 1: items [1 2 6]
	// best effort: items [5]
}

func ExampleEmitLocalitySupplementalBranch() {
	ptx, err := cudamega.EmitLocalitySupplementalBranch("%r1", "%p1", "supplemental_path")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(ptx)
	// Output:
	// mov.u32 %r1, %locality_domain_supplemental_sm;
	// setp.eq.u32 %p1, %r1, 1;
	// @%p1 bra supplemental_path;
}
