package cudamega_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
)

// ExamplePerSM places a two-task chain on two CTAs both ways. Waves gives each
// CTA one tile of each task; PerSM cuts each task into three tiles and deals
// them round-robin, so b's tiles wait for all three of a's.
func ExamplePerSM() {
	g, err := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "a", Rank: 0, Scope: cudataskgraph.ScopeDevice},
		{ID: "b", Rank: 1, Deps: []string{"a"}, Scope: cudataskgraph.ScopeDevice},
	})
	if err != nil {
		log.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"a": {Kind: cudamega.Add, Scalar: 1},
		"b": {Kind: cudamega.Multiply, Scalar: 2},
	}, cudamega.Grid{CTAs: 2, ThreadsPerCTA: 32, MaxElements: 1024}, cudamega.SM80)
	if err != nil {
		log.Fatal(err)
	}
	ids := []string{"a", "b"}
	for _, place := range []cudamega.Placement{cudamega.Waves, cudamega.PerSM{Tiles: 3}} {
		s, err := place.Place(p, 2)
		if err != nil {
			log.Fatal(err)
		}
		for c, list := range s.Lists {
			var descs []string
			for _, d := range list {
				w := ""
				if d[cudamega.DescWaits] > 0 {
					w = fmt.Sprintf("(waits %s at %d)", ids[d[cudamega.DescWait]], d[cudamega.DescWait+1])
				}
				descs = append(descs, fmt.Sprintf("%s%d/%d%s", ids[d[cudamega.DescTask]], d[cudamega.DescTile], d[cudamega.DescTiles], w))
			}
			fmt.Printf("cta %d: %s\n", c, strings.Join(descs, " "))
		}
		fmt.Println("verify:", s.Verify(p), len(s.Bytes()), "bytes")
	}
	// Output:
	// cta 0: a0/2 b0/2(waits a at 2)
	// cta 1: a1/2 b1/2(waits a at 2)
	// verify: <nil> 540 bytes
	// cta 0: a0/3 a2/3 b1/3(waits a at 3)
	// cta 1: a1/3 b0/3(waits a at 3) b2/3(waits a at 3)
	// verify: <nil> 796 bytes
}
