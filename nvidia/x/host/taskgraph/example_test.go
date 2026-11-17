package taskgraph_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/host/taskgraph"
)

func Example() {
	g, _ := taskgraph.New([]taskgraph.Task{{ID: "p", Rank: 0, Scope: taskgraph.ScopeCTA}})
	fmt.Println(len(g.Tasks()))
	// Output: 1
}
