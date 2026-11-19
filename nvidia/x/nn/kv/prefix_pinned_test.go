// SPDX-License-Identifier: Apache-2.0

package kv

import (
	"math/rand/v2"
	"testing"
)

// mruOrder evicts the most recently used block first: the blocks a store
// has just matched or written, were it free to choose them.
type mruOrder struct{}

func (mruOrder) Before(a, b BlockState) bool { return a.LastUsed > b.LastUsed }

// randomOrder answers at random.
type randomOrder struct{ rng *rand.Rand }

func (o randomOrder) Before(a, b BlockState) bool { return o.rng.IntN(2) == 0 }

// TestStoreBlocksKeepsPinned checks that StoreBlocks never evicts a block
// it matched or wrote earlier in the same call, whatever the eviction
// order: after storing a prompt of at most capacity blocks, the whole
// prompt matches.
func TestStoreBlocksKeepsPinned(t *testing.T) {
	const (
		blockSize = 4
		capacity  = 6
	)
	tests := []struct {
		name  string
		order EvictionOrder
	}{
		{"default", nil},
		{"lru", LRUOrder{}},
		{"branch", BranchLRUOrder{}},
		{"mru", mruOrder{}},
		{"random", randomOrder{rand.New(rand.NewPCG(1, 2))}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := NewPrefixBlockCache(blockSize, capacity)
			if err != nil {
				t.Fatal(err)
			}
			if tt.order != nil {
				c.SetEvictionOrder(tt.order)
			}
			rng := rand.New(rand.NewPCG(3, 4))
			for i := range 2000 {
				n := 1 + rng.IntN(capacity)
				tokens := make([]int32, n*blockSize+1)
				for j := range tokens {
					tokens[j] = int32(rng.IntN(3))
				}
				c.StoreBlocks(tokens, n*blockSize)
				if m := c.MatchPrompt(tokens); m.CachedTokens != n*blockSize {
					t.Fatalf("store %d: after storing %d blocks, %d tokens match; want %d", i, n, m.CachedTokens, n*blockSize)
				}
			}
		})
	}
}
