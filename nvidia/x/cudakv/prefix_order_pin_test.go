// SPDX-License-Identifier: Apache-2.0

package cudakv

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"testing"
	"time"
)

// pinWorkloadDigest drives c with a fixed random mix of MatchPrompt and
// StoreBlocks calls that carry no branch metadata, and returns a digest of
// every slot the cache handed back. Eviction decides which slots StoreBlocks
// returns and which blocks MatchPrompt later finds, so the digest changes
// whenever one eviction decision does.
func pinWorkloadDigest(c *PrefixBlockCache) string {
	r := rand.New(rand.NewPCG(181, 1))
	// Eight prompt families share their first blocks, so prompts reuse
	// prefixes and a 24-slot pool must evict.
	var families [8][]int32
	for i := range families {
		families[i] = makeTokenSeq(16*12, int32(1000*(i+1)))
	}
	h := sha256.New()
	var buf [8]byte
	put := func(v int) {
		binary.LittleEndian.PutUint64(buf[:], uint64(v))
		h.Write(buf[:])
	}
	for op := 0; op < 4000; op++ {
		f := families[r.IntN(len(families))]
		n := 16 * (1 + r.IntN(12))
		prompt := append([]int32(nil), f[:n]...)
		if r.IntN(3) == 0 {
			// A divergent tail: same prefix, new blocks.
			prompt = append(prompt, makeTokenSeq(16*(1+r.IntN(3)), int32(50000+op*64))...)
		}
		if r.IntN(2) == 0 {
			m := c.MatchPrompt(prompt)
			put(-1)
			for _, b := range m.Blocks {
				put(b)
			}
		} else {
			put(-2)
			for _, w := range c.StoreBlocks(prompt, len(prompt)) {
				put(w.BlockIndex)
				put(w.PoolSlot)
			}
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

// pinDigest is pinWorkloadDigest on the PrefixBlockCache of commit
// 428f5c0e15, before branch counts and eviction orders existed.
const pinDigest = "ef5947e1c406dbc50ddfff22a8842df70ad066ea80ddbc3288495590683ad03b"

// TestPrefixEvictionPinnedWithoutBranches checks that a cache given no branch
// metadata makes the same eviction decisions as the LRU cache before branch
// counts, under every order.
func TestPrefixEvictionPinnedWithoutBranches(t *testing.T) {
	tests := []struct {
		name  string
		setup func(*PrefixBlockCache)
	}{
		{"default", func(*PrefixBlockCache) {}},
		{"lru", func(c *PrefixBlockCache) { c.SetEvictionOrder(LRUOrder{}) }},
		{"branch-lru", func(c *PrefixBlockCache) { c.SetEvictionOrder(BranchLRUOrder{}) }},
		{"predicted-return", func(c *PrefixBlockCache) {
			c.SetEvictionOrder(PredictedReturnOrder{})
			// A clock that moves 7 s per read, so idle ages span the
			// whole table and pass its 150 s cutoff.
			var now time.Time
			c.SetClock(func() time.Time { now = now.Add(7 * time.Second); return now })
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 24)
			if err != nil {
				t.Fatal(err)
			}
			tt.setup(c)
			if got := pinWorkloadDigest(c); got != pinDigest {
				t.Errorf("digest = %s, want %s", got, pinDigest)
			}
		})
	}
}
