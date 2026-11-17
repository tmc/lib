// SPDX-License-Identifier: Apache-2.0

package kv_test

import (
	"fmt"

	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func ExampleHashPrefixBlocks() {
	tokens := make([]int32, 36)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	hashes := nnkv.HashPrefixBlocks(tokens, nnkv.DefaultPrefixBlockSize)
	h0 := nnkv.HashTokenBlock(0, tokens[:16])
	h1 := nnkv.HashTokenBlock(h0, tokens[16:32])
	fmt.Println(len(hashes), hashes[0] == h0, hashes[1] == h1)
	// Output: 2 true true
}

func ExamplePrefixBlockCache() {
	cache, err := nnkv.NewPrefixBlockCache(nnkv.DefaultPrefixBlockSize, 16)
	if err != nil {
		fmt.Println(err)
		return
	}
	prompt := make([]int32, 160)
	for i := range prompt {
		prompt[i] = int32(100 + i)
	}
	// Cache the 128-token (8-block) shared system prefix.
	writes := cache.StoreBlocks(prompt[:128], 128)
	match := cache.MatchPrompt(prompt)
	fmt.Printf("writes=%d matched=%d suffix=%d rate=%.2f\n",
		len(writes), match.CachedTokens, len(prompt)-match.SuffixStart, cache.HitRate())
	// Output: writes=8 matched=128 suffix=32 rate=0.80
}
