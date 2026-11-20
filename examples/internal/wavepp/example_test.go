// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/wavepp"
)

func Example() {
	coord, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 8},
			{Layers: 16, TotalBlocks: 4},
		},
	})
	if err != nil {
		panic(err)
	}

	// Cold request populates both stages' prefix caches on Finish.
	p1 := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	adm1, err := coord.Admit(1, p1)
	if err != nil {
		panic(err)
	}
	for s := range coord.NumStages() {
		if _, err := coord.MaterializeStage(1, s); err != nil {
			panic(err)
		}
	}
	if err := coord.Finish(1); err != nil {
		panic(err)
	}

	// Second request sharing the first 2 blocks reuses them across both stages.
	p2 := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}
	adm2, err := coord.Admit(2, p2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("req1 endpoint=%d suffix=%d; req2 endpoint=%d suffix=%d\n",
		adm1.Endpoint, adm1.SuffixBlocks, adm2.Endpoint, adm2.SuffixBlocks)
	// Output:
	// req1 endpoint=0 suffix=3; req2 endpoint=2 suffix=1
}
