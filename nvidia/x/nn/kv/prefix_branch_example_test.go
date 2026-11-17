// SPDX-License-Identifier: Apache-2.0

package kv_test

import (
	"fmt"
	"time"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func seq(n int, base int32) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = base + int32(i)
	}
	return out
}

// A paused branch keeps its prefix under BranchLRUOrder while a finished
// branch's newer blocks are evicted.
func ExamplePrefixBlockCache_AttachBranch() {
	const bs = cudakv.DefaultPrefixBlockSize
	c, err := cudakv.NewPrefixBlockCache(bs, 4)
	if err != nil {
		panic(err)
	}
	c.SetEvictionOrder(cudakv.BranchLRUOrder{})

	paused := seq(2*bs+1, 100)
	c.AttachBranch(cudakv.Branch{ID: "agent-1"}, paused)
	c.StoreBlocks(paused, len(paused))

	done := seq(2*bs+1, 900)
	c.AttachBranch(cudakv.Branch{ID: "agent-2"}, done)
	c.StoreBlocks(done, len(done))
	c.EndBranch("agent-2")

	c.StoreBlocks(seq(2*bs, 5000), 2*bs) // needs two slots
	fmt.Println(c.MatchPrompt(paused).CachedTokens)
	// Output: 32
}

func ExamplePredictedReturnOrder() {
	o := cudakv.PredictedReturnOrder{} // the default return table
	idle5 := cudakv.BlockState{LastUsed: 2, Refs: 1, Idle: 5 * time.Second}
	idle30 := cudakv.BlockState{LastUsed: 1, Refs: 1, Idle: 30 * time.Second}
	idle200 := cudakv.BlockState{LastUsed: 3, Refs: 1, Idle: 200 * time.Second}
	fmt.Println(o.Before(idle30, idle5))   // returns later, goes first
	fmt.Println(o.Before(idle200, idle30)) // past 150 s: taken as finished
	// Output:
	// true
	// true
}

func ExampleDefaultReturnTable() {
	t := cudakv.DefaultReturnTable()
	for _, s := range []int{0, 10, 30, 119, 150} {
		fmt.Println(s, t.Remaining(time.Duration(s)*time.Second))
	}
	// Output:
	// 0 21
	// 10 38
	// 30 70
	// 119 29
	// 150 +Inf
}
