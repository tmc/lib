// SPDX-License-Identifier: Apache-2.0

package cudakv

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
	"time"
)

// checkBranchCounts verifies c's counts against model, the context of each
// live branch: every hash in a live context counts exactly the branches
// containing it, and no other hash has a count.
func checkBranchCounts(t *testing.T, c *PrefixBlockCache, model map[string][]int32) {
	t.Helper()
	want := make(map[uint64]int)
	for _, tokens := range model {
		seen := make(map[uint64]bool)
		for _, h := range HashPrefixBlocks(tokens, c.BlockSize()) {
			if !seen[h] {
				seen[h] = true
				want[h]++
			}
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for h, n := range c.refs {
		if n < 0 {
			t.Fatalf("count of block %x = %d, negative", h, n)
		}
		if want[h] != n {
			t.Fatalf("count of block %x = %d, want %d", h, n, want[h])
		}
	}
	for h, n := range want {
		if c.refs[h] != n {
			t.Fatalf("count of block %x = %d, want %d", h, c.refs[h], n)
		}
	}
	if len(c.branches) != len(model) {
		t.Fatalf("%d live branches, want %d", len(c.branches), len(model))
	}
}

// TestBranchCountsProperty drives random fork, extend, compact, stale and
// finish sequences, with matches and stores in between, and checks after
// every step that counts equal the number of live branches containing each
// block, and that finishing every branch releases every count.
func TestBranchCountsProperty(t *testing.T) {
	const bs = DefaultPrefixBlockSize
	for seed := uint64(1); seed <= 40; seed++ {
		t.Run(strconv.FormatUint(seed, 10), func(t *testing.T) {
			r := rand.New(rand.NewPCG(seed, 181))
			c, err := NewPrefixBlockCache(bs, 16)
			if err != nil {
				t.Fatal(err)
			}
			c.SetEvictionOrder(BranchLRUOrder{})
			next := int32(1)
			fresh := func(n int) []int32 {
				out := makeTokenSeq(n, next)
				next += int32(n)
				return out
			}
			system := fresh(4 * bs)
			model := make(map[string][]int32)
			versions := make(map[string]uint64)
			var ids []string
			newID := 0
			attach := func(id string, v uint64, tokens []int32) {
				t.Helper()
				if err := c.AttachBranch(Branch{ID: id, Version: v}, tokens); err != nil {
					t.Fatalf("AttachBranch(%s, %d): %v", id, v, err)
				}
				model[id] = tokens
				versions[id] = v
				if r.IntN(2) == 0 {
					c.MatchPrompt(tokens)
				} else {
					c.StoreBlocks(tokens, len(tokens))
				}
			}
			pick := func() string { return ids[r.IntN(len(ids))] }
			for step := 0; step < 300; step++ {
				op := r.IntN(10)
				if len(ids) == 0 {
					op = 0
				}
				switch {
				case op <= 1: // a new root, or a fork of a live branch
					id := fmt.Sprintf("b%d", newID)
					newID++
					tokens := append(append([]int32(nil), system...), fresh(r.IntN(3*bs))...)
					if len(ids) > 0 && op == 1 {
						parent := model[pick()]
						k := r.IntN(len(parent) + 1)
						tokens = append(append([]int32(nil), parent[:k]...), fresh(r.IntN(3*bs)+1)...)
					}
					ids = append(ids, id)
					attach(id, 0, tokens)
				case op <= 4: // a consecutive call: same version, appended tokens
					id := pick()
					tokens := append(append([]int32(nil), model[id]...), fresh(r.IntN(3*bs))...)
					attach(id, versions[id], tokens)
				case op == 5: // a compaction: new version, rewritten context
					id := pick()
					old := model[id]
					tail := old[len(old)-min(len(old), r.IntN(2*bs)):]
					tokens := append(append(append([]int32(nil), system...), fresh(r.IntN(2*bs))...), tail...)
					attach(id, versions[id]+1+uint64(r.IntN(2)), tokens)
				case op == 6: // a late request of an older version
					id := pick()
					if versions[id] == 0 {
						continue
					}
					err := c.AttachBranch(Branch{ID: id, Version: versions[id] - 1}, fresh(2*bs))
					if !errors.Is(err, ErrStaleBranch) {
						t.Fatalf("stale AttachBranch = %v, want ErrStaleBranch", err)
					}
				case op == 7: // a capped or retried prompt that does not extend
					id := pick()
					old := model[id]
					if err := c.AttachBranch(Branch{ID: id, Version: versions[id]}, old[:len(old)/2]); err != nil {
						t.Fatal(err)
					}
				default: // a finished branch
					i := r.IntN(len(ids))
					c.EndBranch(ids[i])
					delete(model, ids[i])
					ids = append(ids[:i], ids[i+1:]...)
				}
				checkBranchCounts(t, c, model)
			}
			for _, id := range ids {
				c.EndBranch(id)
				delete(model, id)
			}
			checkBranchCounts(t, c, model)
			if len(c.refs) != 0 {
				t.Fatalf("%d counts held after every branch ended", len(c.refs))
			}
		})
	}
}

func TestAttachBranch(t *testing.T) {
	const bs = DefaultPrefixBlockSize
	sys := makeTokenSeq(2*bs, 1)
	a := append(append([]int32(nil), sys...), makeTokenSeq(2*bs, 1000)...)
	b := append(append([]int32(nil), sys...), makeTokenSeq(bs, 2000)...)
	h := func(tokens []int32, i int) uint64 { return HashPrefixBlocks(tokens, bs)[i] }
	type call struct {
		id      string
		version uint64
		tokens  []int32
		end     bool
		wantErr error
	}
	tests := []struct {
		name  string
		calls []call
		want  map[uint64]int
	}{
		{"root", []call{{id: "a", tokens: a}},
			map[uint64]int{h(a, 0): 1, h(a, 1): 1, h(a, 2): 1, h(a, 3): 1}},
		{"fork shares prefix", []call{{id: "a", tokens: a}, {id: "b", tokens: b}},
			map[uint64]int{h(a, 0): 2, h(a, 1): 2, h(a, 2): 1, h(a, 3): 1, h(b, 2): 1}},
		{"extend counts once", []call{{id: "a", tokens: a[:2*bs]}, {id: "a", tokens: a}, {id: "a", tokens: a}},
			map[uint64]int{h(a, 0): 1, h(a, 1): 1, h(a, 2): 1, h(a, 3): 1}},
		{"shorter same version ignored", []call{{id: "a", tokens: a}, {id: "a", tokens: a[:bs]}},
			map[uint64]int{h(a, 0): 1, h(a, 1): 1, h(a, 2): 1, h(a, 3): 1}},
		{"divergent same version ignored", []call{{id: "a", tokens: a}, {id: "a", tokens: append(append([]int32(nil), b...), makeTokenSeq(4*bs, 7000)...)}},
			map[uint64]int{h(a, 0): 1, h(a, 1): 1, h(a, 2): 1, h(a, 3): 1}},
		{"compaction releases dropped", []call{{id: "a", tokens: a}, {id: "a", version: 1, tokens: b}},
			map[uint64]int{h(b, 0): 1, h(b, 1): 1, h(b, 2): 1}},
		{"stale version", []call{{id: "a", version: 2, tokens: a}, {id: "a", version: 1, tokens: b, wantErr: ErrStaleBranch}},
			map[uint64]int{h(a, 0): 1, h(a, 1): 1, h(a, 2): 1, h(a, 3): 1}},
		{"end releases all", []call{{id: "a", tokens: a}, {id: "b", tokens: b}, {id: "a", end: true}},
			map[uint64]int{h(b, 0): 1, h(b, 1): 1, h(b, 2): 1}},
		{"end unknown", []call{{id: "a", end: true}}, map[uint64]int{}},
		{"partial block not counted", []call{{id: "a", tokens: a[:bs+5]}}, map[uint64]int{h(a, 0): 1}},
		{"no id", []call{{tokens: a, wantErr: errors.New("")}}, map[uint64]int{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := NewPrefixBlockCache(bs, 4)
			if err != nil {
				t.Fatal(err)
			}
			for _, call := range tt.calls {
				if call.end {
					c.EndBranch(call.id)
					continue
				}
				err := c.AttachBranch(Branch{ID: call.id, Version: call.version}, call.tokens)
				switch {
				case call.wantErr == nil && err != nil:
					t.Fatalf("AttachBranch: %v", err)
				case call.wantErr != nil && err == nil:
					t.Fatalf("AttachBranch: nil error, want %v", call.wantErr)
				case errors.Is(call.wantErr, ErrStaleBranch) && !errors.Is(err, ErrStaleBranch):
					t.Fatalf("AttachBranch: %v, want ErrStaleBranch", err)
				}
			}
			if len(c.refs) != len(tt.want) {
				t.Errorf("%d counted blocks, want %d", len(c.refs), len(tt.want))
			}
			for hash, n := range tt.want {
				if got := c.BranchRefs(hash); got != n {
					t.Errorf("BranchRefs(%x) = %d, want %d", hash, got, n)
				}
			}
		})
	}
}

// TestBranchLRUKeepsReferencedBlocks checks that the branch-aware orders
// evict an unreferenced block before an older referenced one, and that LRU
// does not.
func TestBranchLRUKeepsReferencedBlocks(t *testing.T) {
	const bs = DefaultPrefixBlockSize
	paused := makeTokenSeq(2*bs+1, 100) // a paused branch: 2 blocks, older
	done := makeTokenSeq(2*bs+1, 900)   // a finished branch: 2 blocks, newer
	tests := []struct {
		order    EvictionOrder
		wantKept bool
	}{
		{nil, false},
		{LRUOrder{}, false},
		{BranchLRUOrder{}, true},
		{PredictedReturnOrder{}, true},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%T", tt.order), func(t *testing.T) {
			c, err := NewPrefixBlockCache(bs, 4)
			if err != nil {
				t.Fatal(err)
			}
			c.SetEvictionOrder(tt.order)
			if err := c.AttachBranch(Branch{ID: "paused"}, paused); err != nil {
				t.Fatal(err)
			}
			c.StoreBlocks(paused, len(paused))
			if err := c.AttachBranch(Branch{ID: "done"}, done); err != nil {
				t.Fatal(err)
			}
			c.StoreBlocks(done, len(done))
			c.EndBranch("done")
			// Two new blocks: LRU evicts the paused branch's older blocks.
			c.StoreBlocks(makeTokenSeq(2*bs, 5000), 2*bs)
			got := c.MatchPrompt(paused).CachedTokens == 2*bs
			if got != tt.wantKept {
				t.Errorf("paused branch kept = %v, want %v", got, tt.wantKept)
			}
		})
	}
}

func TestEvictionOrderBefore(t *testing.T) {
	sec := func(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }
	tests := []struct {
		name  string
		order EvictionOrder
		a, b  BlockState
		want  bool
	}{
		{"lru older first", LRUOrder{}, BlockState{LastUsed: 1, Refs: 5}, BlockState{LastUsed: 2}, true},
		{"lru newer last", LRUOrder{}, BlockState{LastUsed: 2}, BlockState{LastUsed: 1, Refs: 5}, false},
		{"branch unreferenced first", BranchLRUOrder{}, BlockState{LastUsed: 9}, BlockState{LastUsed: 1, Refs: 1}, true},
		{"branch referenced last", BranchLRUOrder{}, BlockState{LastUsed: 1, Refs: 1}, BlockState{LastUsed: 9}, false},
		{"branch count magnitude ignored", BranchLRUOrder{}, BlockState{LastUsed: 1, Refs: 9}, BlockState{LastUsed: 2, Refs: 1}, true},
		{"predicted unreferenced first", PredictedReturnOrder{}, BlockState{LastUsed: 9}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(200)}, true},
		{"predicted unreferenced lru", PredictedReturnOrder{}, BlockState{LastUsed: 1, Idle: sec(30)}, BlockState{LastUsed: 2, Idle: sec(0)}, true},
		// m(30) = 70 s, m(0) = 21 s: the block idle 30 s returns later.
		{"predicted later return first", PredictedReturnOrder{}, BlockState{LastUsed: 2, Refs: 1, Idle: sec(30)}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(0)}, true},
		// m(115) = 29 s, m(5) = 29.5 s: idle 5 s goes first.
		{"predicted not monotone in idle", PredictedReturnOrder{}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(115)}, BlockState{LastUsed: 2, Refs: 1, Idle: sec(5)}, false},
		{"predicted dead first", PredictedReturnOrder{}, BlockState{LastUsed: 2, Refs: 1, Idle: sec(150)}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(30)}, true},
		{"predicted tie lru", PredictedReturnOrder{}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(119)}, BlockState{LastUsed: 2, Refs: 1, Idle: sec(140)}, true},
		{"predicted custom table", PredictedReturnOrder{Table: FixedReturnTable([]float64{5, 1}, 0)}, BlockState{LastUsed: 2, Refs: 1, Idle: sec(0.5)}, BlockState{LastUsed: 1, Refs: 1, Idle: sec(1)}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.order.Before(tt.a, tt.b); got != tt.want {
				t.Errorf("Before(%+v, %+v) = %v, want %v", tt.a, tt.b, got, tt.want)
			}
		})
	}
}

// pythonReturnTable is DEFAULT_FIXED_TABLE.m_s printed by EvolvingInfra's
// retention_order.py at 503650d.
const pythonReturnTable = "21.0,22.7,24.4,26.1,27.8,29.5,31.2,32.9,34.6,36.3,38.0,40.2,42.4,44.6,46.8,49.0,51.2,53.4,55.6,57.8,60.0,61.0,62.0,63.0,64.0,65.0,66.0,67.0,68.0,69.0,70.0,69.9,69.8,69.7,69.6,69.5,69.4,69.3,69.2,69.1,69.0,68.9,68.8,68.7,68.6,68.5,68.4,68.3,68.2,68.1,68.0,67.9,67.8,67.7,67.6,67.5,67.4,67.3,67.2,67.1,67.0,66.4,65.8,65.2,64.6,64.0,63.4,62.8,62.2,61.6,61.0,60.4,59.8,59.2,58.6,58.0,57.4,56.8,56.2,55.6,55.0,54.4,53.8,53.2,52.6,52.0,51.4,50.8,50.2,49.6,49.0,48.2,47.4,46.6,45.8,45.0,44.2,43.4,42.6,41.8,41.0,40.2,39.4,38.6,37.8,37.0,36.2,35.4,34.6,33.8,33.0,32.2,31.4,30.6,29.8,29.0,29.0,29.0,29.0,29.0"

func TestDefaultReturnTableMatchesReference(t *testing.T) {
	m := InterpolateReturnAnchors(defaultReturnAnchors[:], defaultReturnBins)
	want := strings.Split(pythonReturnTable, ",")
	if len(m) != len(want) {
		t.Fatalf("%d bins, want %d", len(m), len(want))
	}
	for i, w := range want {
		if got := strconv.FormatFloat(m[i], 'f', 1, 64); got != w {
			t.Errorf("m[%d] = %s, want %s", i, got, w)
		}
	}
	// m_of_age at the ages printed by the reference.
	tab := DefaultReturnTable()
	ages := []float64{0, 0.99, 1, 9.5, 119, 119.9, 120, 149.9, 150, 1e9}
	wantM := []float64{21, 21, 22.7, 36.3, 29, 29, 29, 29, math.Inf(1), math.Inf(1)}
	for i, a := range ages {
		if got := tab.Remaining(time.Duration(a * float64(time.Second))); got != wantM[i] {
			t.Errorf("Remaining(%vs) = %v, want %v", a, got, wantM[i])
		}
	}
}

// TestInterpolateReturnAnchors checks anchors whose interpolated values are
// not multiples of 0.1, which the default anchors never produce, against
// interpolate_anchors of EvolvingInfra's retention_order.py at 503650d.
func TestInterpolateReturnAnchors(t *testing.T) {
	const want = "0.0,0.3,0.7,1.0,1.1,1.3,1.4,1.6,1.7,1.9,2.0,2.3,2.7,3.0,3.0,3.0"
	anchors := [][2]float64{{0, 0}, {3, 1}, {10, 2}, {13, 3}}
	var got []string
	for _, v := range InterpolateReturnAnchors(anchors, 16) {
		got = append(got, strconv.FormatFloat(v, 'f', 1, 64))
	}
	if s := strings.Join(got, ","); s != want {
		t.Errorf("InterpolateReturnAnchors = %s\nwant %s", s, want)
	}
}
