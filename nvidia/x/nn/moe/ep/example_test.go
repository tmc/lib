// SPDX-License-Identifier: Apache-2.0

package ep_test

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/nvidia/x/nn/moe/ep"
)

func Example() {
	const (
		worldSize  = 2
		numExperts = 4
		topK       = 2
		hiddenDim  = 4
		interDim   = 4
	)

	ex, err := ep.NewLoopbackExchange(worldSize)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer ex.Close()

	experts := make(map[int]ep.ExpertWeights, numExperts)
	for id := 0; id < numExperts; id++ {
		wGate := make([]float32, interDim*hiddenDim)
		wUp := make([]float32, interDim*hiddenDim)
		wDown := make([]float32, hiddenDim*interDim)
		for i := range wGate {
			scale := float32(id+1) * 0.05
			wGate[i] = scale * float32((i%3)+1)
			wUp[i] = scale * float32(((i+1)%3)+1)
			wDown[i] = scale * float32(((i+2)%3)+1)
		}
		experts[id] = ep.ExpertWeights{
			LogicalID: id,
			HiddenDim: hiddenDim,
			InterDim:  interDim,
			WGate:     wGate,
			WUp:       wUp,
			WDown:     wDown,
		}
	}

	placement, err := ep.InitialPlacement(numExperts, numExperts)
	if err != nil {
		fmt.Println(err)
		return
	}
	cfg := ep.DefaultConfig(worldSize, numExperts, topK, hiddenDim)

	workers := make([]*ep.RankWorker, worldSize)
	for r := 0; r < worldSize; r++ {
		shards := []ep.ExpertWeights{experts[int(placement[r*2])], experts[int(placement[r*2+1])]}
		w, err := ep.NewRankWorker(cfg, r, ex, placement, shards)
		if err != nil {
			fmt.Println(err)
			return
		}
		workers[r] = w
	}

	// Rank 0's token selects remote experts 2 and 3 (both on rank 1);
	// Rank 1's token selects remote experts 0 and 1 (both on rank 0).
	tokens := [][][]float32{
		{{0.5, -0.25, 0.75, 0.2}},
		{{-0.4, 0.6, 0.1, 0.8}},
	}
	logits := [][][]float32{
		{{0.1, 0.2, 3.0, 2.5}},
		{{2.8, 2.4, 0.1, 0.0}},
	}

	outs := make([][][]float32, worldSize)
	stats := make([]ep.StepStats, worldSize)
	errs := make([]error, worldSize)
	var wg sync.WaitGroup
	for r := 0; r < worldSize; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			outs[r], stats[r], errs[r] = workers[r].ForwardStep(context.Background(), tokens[r], logits[r])
		}(r)
	}
	wg.Wait()
	for r := 0; r < worldSize; r++ {
		if errs[r] != nil {
			fmt.Println(errs[r])
			return
		}
	}

	allTokens := append(append([][]float32(nil), tokens[0]...), tokens[1]...)
	allLogits := append(append([][]float32(nil), logits[0]...), logits[1]...)
	oracle, err := ep.MonolithicForward(allTokens, allLogits, topK, experts, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	got := append(append([][]float32(nil), outs[0]...), outs[1]...)
	var maxDiff float64
	for t := range oracle {
		for d := range oracle[t] {
			if diff := math.Abs(float64(got[t][d] - oracle[t][d])); diff > maxDiff {
				maxDiff = diff
			}
		}
	}
	fmt.Printf("parity=%v dedup_saved=%v\n", maxDiff < 1e-5, stats[0].WireBytesSent < stats[0].NaiveWireBytes)
	// Output:
	// parity=true dedup_saved=true
}
