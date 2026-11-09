// SPDX-License-Identifier: Apache-2.0

package cudakv

import (
	"math"
	"reflect"
	"testing"
)

func makeTokenSeq(n int, base int32) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = base + int32(i)
	}
	return out
}

func (c *PrefixBlockCache) corruptSlotHash(poolSlot int, badHash uint64) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if poolSlot < 0 || poolSlot >= len(c.slots) || !c.slots[poolSlot].valid {
		return false
	}
	c.slots[poolSlot].hash = badHash
	return true
}

func (c *PrefixBlockCache) corruptSlotToken(poolSlot, tokenOffset int, badToken int32) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if poolSlot < 0 || poolSlot >= len(c.slots) || !c.slots[poolSlot].valid {
		return false
	}
	if tokenOffset < 0 || tokenOffset >= len(c.slots[poolSlot].tokens) {
		return false
	}
	c.slots[poolSlot].tokens[tokenOffset] = badToken
	return true
}

func TestHashPrefixBlocksCumulativeChain(t *testing.T) {
	tokens := makeTokenSeq(64, 10)
	hashes := HashPrefixBlocks(tokens, DefaultPrefixBlockSize)
	if len(hashes) != 4 {
		t.Fatalf("len(HashPrefixBlocks) = %d, want 4", len(hashes))
	}
	var parent uint64
	for b := 0; b < 4; b++ {
		want := HashTokenBlock(parent, tokens[b*16:(b+1)*16])
		if hashes[b] != want {
			t.Fatalf("block %d hash = %#x, want %#x", b, hashes[b], want)
		}
		parent = want
	}

	// Mutating a single token in block 1 must preserve block 0's hash and
	// change block 1, 2, and 3.
	mutated := append([]int32(nil), tokens...)
	mutated[16+5] ^= 0x7fff
	mutHashes := HashPrefixBlocks(mutated, DefaultPrefixBlockSize)
	if mutHashes[0] != hashes[0] {
		t.Fatalf("block 0 hash changed when only block 1 was mutated")
	}
	for b := 1; b < 4; b++ {
		if mutHashes[b] == hashes[b] {
			t.Fatalf("block %d hash did not change after mutation in block 1", b)
		}
	}
}

func TestPrefixBlockCacheSuffixInvariant(t *testing.T) {
	cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 32)
	if err != nil {
		t.Fatalf("NewPrefixBlockCache: %v", err)
	}
	system128 := makeTokenSeq(128, 1000)
	writes := cache.StoreBlocks(system128, len(system128))
	if len(writes) != 8 {
		t.Fatalf("StoreBlocks(128) wrote %d blocks, want 8", len(writes))
	}

	tests := []struct {
		name           string
		prompt         []int32
		wantBlocks     []int
		wantCachedToks int
		wantSuffixRem  int
	}{
		{
			name:           "short_prompt_16_tokens_leaves_all_to_prefill",
			prompt:         system128[:16],
			wantBlocks:     nil,
			wantCachedToks: 0,
			wantSuffixRem:  16,
		},
		{
			name:           "17_tokens_matches_1_block_leaves_1_token",
			prompt:         system128[:17],
			wantBlocks:     []int{0},
			wantCachedToks: 16,
			wantSuffixRem:  1,
		},
		{
			name:           "exact_128_token_prompt_matches_7_blocks_leaves_16_tokens",
			prompt:         system128,
			wantBlocks:     []int{0, 1, 2, 3, 4, 5, 6},
			wantCachedToks: 112,
			wantSuffixRem:  16,
		},
		{
			name:           "160_token_prompt_with_128_cached_prefix_matches_all_8_blocks",
			prompt:         append(append([]int32(nil), system128...), makeTokenSeq(32, 5000)...),
			wantBlocks:     []int{0, 1, 2, 3, 4, 5, 6, 7},
			wantCachedToks: 128,
			wantSuffixRem:  32,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := cache.MatchPrompt(tt.prompt)
			if got.CachedTokens != tt.wantCachedToks {
				t.Fatalf("CachedTokens = %d, want %d", got.CachedTokens, tt.wantCachedToks)
			}
			if got.SuffixStart != tt.wantCachedToks {
				t.Fatalf("SuffixStart = %d, want %d", got.SuffixStart, tt.wantCachedToks)
			}
			if rem := len(tt.prompt) - got.SuffixStart; rem != tt.wantSuffixRem {
				t.Fatalf("remaining suffix tokens = %d, want %d", rem, tt.wantSuffixRem)
			}
			if !reflect.DeepEqual(got.Blocks, tt.wantBlocks) {
				t.Fatalf("Blocks = %v, want %v", got.Blocks, tt.wantBlocks)
			}
		})
	}
}

func TestPrefixBlockCacheInvalidatesFromMutatedOrCorruptedBlock(t *testing.T) {
	cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 32)
	if err != nil {
		t.Fatalf("NewPrefixBlockCache: %v", err)
	}
	base := makeTokenSeq(160, 200)
	if writes := cache.StoreBlocks(base[:128], 128); len(writes) != 8 {
		t.Fatalf("StoreBlocks wrote %d blocks, want 8", len(writes))
	}

	// Single-token mutation in block 3 (token 52) invalidates blocks >= 3 and
	// preserves blocks 0, 1, 2 (48 tokens).
	mutPrompt := append([]int32(nil), base...)
	mutPrompt[3*16+4] = 999999
	match := cache.MatchPrompt(mutPrompt)
	if match.CachedTokens != 48 || !reflect.DeepEqual(match.Blocks, []int{0, 1, 2}) {
		t.Fatalf("mutated block 3: CachedTokens=%d Blocks=%v, want 48 and [0 1 2]", match.CachedTokens, match.Blocks)
	}

	// Corrupting the stored hash of pool slot 4 invalidates blocks >= 4 on the
	// unmutated prompt while preserving blocks 0..3 (64 tokens).
	if !cache.corruptSlotHash(4, 0xdeadbeefcafebabe) {
		t.Fatal("corruptSlotHash(4) returned false")
	}
	corruptMatch := cache.MatchPrompt(base)
	if corruptMatch.CachedTokens != 64 || !reflect.DeepEqual(corruptMatch.Blocks, []int{0, 1, 2, 3}) {
		t.Fatalf("corrupted slot 4: CachedTokens=%d Blocks=%v, want 64 and [0 1 2 3]", corruptMatch.CachedTokens, corruptMatch.Blocks)
	}
}

func TestPrefixBlockCacheLRUEvictionAndMetrics(t *testing.T) {
	cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 4)
	if err != nil {
		t.Fatalf("NewPrefixBlockCache: %v", err)
	}
	seqA := makeTokenSeq(80, 1000) // 4 cached blocks + 16 suffix
	seqB := makeTokenSeq(80, 2000)

	if writes := cache.StoreBlocks(seqA[:64], 64); len(writes) != 4 {
		t.Fatalf("StoreBlocks(seqA) wrote %d blocks, want 4", len(writes))
	}
	// Touch blocks 0 and 1 of seqA so blocks 2 and 3 are the oldest.
	touch := append(append([]int32(nil), seqA[:32]...), makeTokenSeq(16, 9000)...)
	if got := cache.MatchPrompt(touch); got.CachedTokens != 32 {
		t.Fatalf("MatchPrompt(touch) = %d cached tokens, want 32", got.CachedTokens)
	}
	// Storing 2 blocks of seqB should evict slots 2 and 3 (the LRU slots) while
	// keeping slots 0 and 1 of seqA intact.
	writesB := cache.StoreBlocks(seqB[:32], 32)
	if len(writesB) != 2 {
		t.Fatalf("StoreBlocks(seqB[:32]) wrote %d blocks, want 2", len(writesB))
	}
	if got := cache.MatchPrompt(seqA); got.CachedTokens != 32 || !reflect.DeepEqual(got.Blocks, []int{0, 1}) {
		t.Fatalf("after eviction MatchPrompt(seqA) = %d (%v), want 32 ([0 1])", got.CachedTokens, got.Blocks)
	}

	// Verify hit/total token accounting.
	wantHits := uint64(32 + 32)
	wantTotal := uint64(len(touch) + len(seqA))
	if cache.HitsTokens() != wantHits || cache.TotalTokens() != wantTotal {
		t.Fatalf("counters = %d / %d, want %d / %d", cache.HitsTokens(), cache.TotalTokens(), wantHits, wantTotal)
	}
	wantRate := float64(wantHits) / float64(wantTotal)
	if math.Abs(cache.HitRate()-wantRate) > 1e-12 {
		t.Fatalf("HitRate() = %v, want %v", cache.HitRate(), wantRate)
	}
}

func TestParentLineageChainCollision(t *testing.T) {
	oldMask := hashTokenBlockMask
	hashTokenBlockMask = 0xff
	t.Cleanup(func() {
		hashTokenBlockMask = oldMask
	})

	p0 := makeTokenSeq(DefaultPrefixBlockSize, 100)
	hp0 := HashTokenBlock(0, p0)
	var q0 []int32
	for seed := int32(200); seed < 10000; seed += 16 {
		cand := makeTokenSeq(DefaultPrefixBlockSize, seed)
		if HashTokenBlock(0, cand) == hp0 {
			q0 = cand
			break
		}
	}
	if q0 == nil {
		t.Fatal("failed to find colliding block under 8-bit hash mask")
	}
	child := makeTokenSeq(DefaultPrefixBlockSize, 50000)

	cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 8)
	if err != nil {
		t.Fatalf("NewPrefixBlockCache: %v", err)
	}
	// Store Q0|child (2 blocks), then overwrite the H(Q0)==H(P0) root with P0.
	qPrompt := append(append([]int32(nil), q0...), child...)
	if writes := cache.StoreBlocks(qPrompt, len(qPrompt)); len(writes) != 2 {
		t.Fatalf("StoreBlocks(Q0|child) wrote %d blocks, want 2", len(writes))
	}
	if writes := cache.StoreBlocks(p0, len(p0)); len(writes) != 1 {
		t.Fatalf("StoreBlocks(P0) wrote %d blocks, want 1", len(writes))
	}

	// Querying P0|child|x must match P0 (16 tokens) and reject child because
	// child's parent slot/gen points to the overwritten Q0 entry, not P0.
	query := append(append(append([]int32(nil), p0...), child...), 42)
	m := cache.MatchPrompt(query)
	if m.CachedTokens != DefaultPrefixBlockSize || len(m.Blocks) != 1 {
		t.Fatalf("MatchPrompt(P0|child|x) CachedTokens=%d Blocks=%v, want %d (1 block); child with colliding parentHash was accepted", m.CachedTokens, m.Blocks, DefaultPrefixBlockSize)
	}

	// Storing P0|child must also detect that child's parent lineage differs from P0
	// and must emit a fresh write for child rather than reusing Q0|child's slot.
	pPrompt := append(append([]int32(nil), p0...), child...)
	writes := cache.StoreBlocks(pPrompt, len(pPrompt))
	if len(writes) != 1 || writes[0].BlockIndex != 1 {
		t.Fatalf("StoreBlocks(P0|child) writes = %+v, want 1 write for BlockIndex 1", writes)
	}
	mAfter := cache.MatchPrompt(query)
	if mAfter.CachedTokens != 2*DefaultPrefixBlockSize || len(mAfter.Blocks) != 2 {
		t.Fatalf("after storing P0|child: MatchPrompt CachedTokens=%d Blocks=%v, want %d (2 blocks)", mAfter.CachedTokens, mAfter.Blocks, 2*DefaultPrefixBlockSize)
	}
}

func TestPrefixBlockCacheMutantInvariants(t *testing.T) {
	t.Run("MatchRejectsCorruptedSlotToken_M1", func(t *testing.T) {
		cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 8)
		if err != nil {
			t.Fatal(err)
		}
		seq := makeTokenSeq(32, 300)
		cache.StoreBlocks(seq[:16], 16)
		if !cache.corruptSlotToken(0, 7, -99999) {
			t.Fatal("corruptSlotToken failed")
		}
		if got := cache.MatchPrompt(seq); got.CachedTokens != 0 {
			t.Fatalf("MatchPrompt accepted slot with corrupted token: CachedTokens=%d", got.CachedTokens)
		}
	})

	t.Run("MatchRejectsCorruptedParentHash_M2", func(t *testing.T) {
		cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 8)
		if err != nil {
			t.Fatal(err)
		}
		seq := makeTokenSeq(32, 400)
		cache.StoreBlocks(seq[:16], 16)
		cache.mu.Lock()
		cache.slots[0].parentHash = 0xdeadbeefcafebabe
		cache.mu.Unlock()
		if got := cache.MatchPrompt(seq); got.CachedTokens != 0 {
			t.Fatalf("MatchPrompt accepted slot with mismatched parentHash: CachedTokens=%d", got.CachedTokens)
		}
	})

	t.Run("StorePinsEarlierBlocksOfSamePrompt_M4", func(t *testing.T) {
		cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 1)
		if err != nil {
			t.Fatal(err)
		}
		seq := makeTokenSeq(32, 500)
		writes := cache.StoreBlocks(seq, 32)
		if len(writes) != 1 || writes[0].BlockIndex != 0 || writes[0].PoolSlot != 0 {
			t.Fatalf("StoreBlocks into 1-slot cache returned writes=%+v, want single write for block 0 in slot 0", writes)
		}
		if got := cache.MatchPrompt(seq); got.CachedTokens != 16 {
			t.Fatalf("MatchPrompt after 1-slot StoreBlocks: CachedTokens=%d, want 16 (block 0 must remain pinned during StoreBlocks)", got.CachedTokens)
		}
	})

	t.Run("StoreRewritesSlotWhenStoredTokenCorrupted_M8", func(t *testing.T) {
		cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 4)
		if err != nil {
			t.Fatal(err)
		}
		seq := makeTokenSeq(32, 600)
		if writes := cache.StoreBlocks(seq[:16], 16); len(writes) != 1 {
			t.Fatalf("initial StoreBlocks wrote %d blocks, want 1", len(writes))
		}
		if !cache.corruptSlotToken(0, 0, -123456) {
			t.Fatal("corruptSlotToken failed")
		}
		writes := cache.StoreBlocks(seq[:16], 16)
		if len(writes) != 1 {
			t.Fatalf("StoreBlocks on token-corrupted slot wrote %d blocks, want 1", len(writes))
		}
		if got := cache.MatchPrompt(seq); got.CachedTokens != 16 {
			t.Fatalf("MatchPrompt after repairing slot: CachedTokens=%d, want 16", got.CachedTokens)
		}
	})

	t.Run("StoreIgnoresTrailingPartialBlock_M10", func(t *testing.T) {
		cache, err := NewPrefixBlockCache(DefaultPrefixBlockSize, 8)
		if err != nil {
			t.Fatal(err)
		}
		seq := makeTokenSeq(32, 700)
		writes := cache.StoreBlocks(seq, 20)
		if len(writes) != 1 {
			t.Fatalf("StoreBlocks(len=32, upToTokens=20) wrote %d blocks, want 1 complete block", len(writes))
		}
		if cache.Entries() != 1 {
			t.Fatalf("Entries() = %d, want 1", cache.Entries())
		}
	})
}
