package policysearch_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/examples/internal/policysearch"
	"github.com/tmc/lib/nvidia/x/goodput"
)

func Example() {
	slo := goodput.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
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
