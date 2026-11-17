package policysearch_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/examples/internal/policysearch"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

func Example() {
	slo := timing.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	sim := &policysearch.Simulator{
		Config: pdsim.DefaultSimConfig(pdsim.DefaultL4Llama1BCostModel(), pdsim.LevelNode, 2),
		SLO:    slo,
	}
	cands, err := policysearch.NodeCandidates(2)
	if err != nil {
		log.Fatal(err)
	}
	var cells []policysearch.Cell
	for _, c := range []int{16, 32} {
		cells = append(cells, policysearch.Cell{
			Name:        fmt.Sprintf("var/c%d", c),
			Requests:    pdsim.VarWorkloadPointSet(1, 2),
			Concurrency: c,
		})
	}
	res, err := policysearch.Search(sim, cands, cells)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Candidates[res.Best].Name)
	// Output:
	// roles=1P/1D/0M
}

func ExampleTwoLevelSearch() {
	m := pdsim.DefaultL4Llama1BCostModel()
	slo := timing.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	sim := &policysearch.Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: slo}
	structs, err := policysearch.GPUStructures(m, slo.ITLP99)
	if err != nil {
		log.Fatal(err)
	}
	cells := []policysearch.Cell{{Name: "var/c16", Requests: pdsim.VarWorkloadPointSet(1, 1), Concurrency: 16}}
	res, err := policysearch.TwoLevelSearch(sim, structs, cells)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Best().Name)
	// Output:
	// mixed | planner itl<=13.5ms
}
