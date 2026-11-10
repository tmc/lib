package policysearch_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/examples/internal/policysearch"
)

func Example() {
	slo := policysearch.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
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

func ExampleRateLadder_Search() {
	// A server that meets the SLO up to 7.3 req/s.
	meets := func(rate float64, run int) (bool, error) { return rate <= 7.3, nil }
	l := policysearch.RateLadder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2}
	res, err := l.Search(meets)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("goodput %.2f req/s after %d rates\n", res.Goodput, len(res.Trials))
	// Output:
	// goodput 7.25 req/s after 10 rates
}
