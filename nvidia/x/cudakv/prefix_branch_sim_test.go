// SPDX-License-Identifier: Apache-2.0

package cudakv

import (
	"container/heap"
	"flag"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
	"time"
)

// This file replays synthetic agent traces through a PrefixBlockCache
// under each eviction order. The generator lives here, in test code only:
// real traces are replayed by the serving trace tools, not by cudakv.

var kvsimReport = flag.Bool("kvsim.report", false, "log the full eviction simulation table")

// A simShape describes one synthetic agent workload.
type simShape struct {
	name       string
	concurrent int                            // root agents alive at once
	roots      int                            // root agents over the trace
	turns      [2]int                         // turns per root, [lo, hi)
	gap        func(*rand.Rand) time.Duration // pause before a turn
	forkP      float64                        // chance a turn spawns a sub-agent
	subTurns   [2]int                         // turns per sub-agent
	compactAt  int                            // context tokens that trigger compaction
}

func uniform(r *rand.Rand, lo, hi float64) time.Duration {
	return time.Duration((lo + r.Float64()*(hi-lo)) * float64(time.Second))
}

var simShapes = []simShape{
	{
		// Pauses like the trace the default return table was fitted on:
		// tool waits capped at 120 s.
		name: "fitted", concurrent: 12, roots: 36, turns: [2]int{8, 20},
		gap: func(r *rand.Rand) time.Duration {
			switch p := r.Float64(); {
			case p < 0.5:
				return uniform(r, 1, 10)
			case p < 0.8:
				return uniform(r, 10, 60)
			default:
				return uniform(r, 60, 120)
			}
		},
		forkP: 0.15, subTurns: [2]int{2, 6}, compactAt: 3072,
	},
	{
		// Held out: fast tools, every pause under 5 s.
		name: "fast-tools", concurrent: 12, roots: 36, turns: [2]int{8, 20},
		gap:   func(r *rand.Rand) time.Duration { return uniform(r, 0.2, 5) },
		forkP: 0.15, subTurns: [2]int{2, 6}, compactAt: 3072,
	},
	{
		// Held out: a person in the loop; 40% of pauses run past the
		// table's 150 s cutoff and the branch still returns.
		name: "human-pauses", concurrent: 12, roots: 36, turns: [2]int{8, 20},
		gap: func(r *rand.Rand) time.Duration {
			if r.Float64() < 0.6 {
				return uniform(r, 1, 10)
			}
			return uniform(r, 150, 300)
		},
		forkP: 0.15, subTurns: [2]int{2, 6}, compactAt: 3072,
	},
}

// A simEvent is one request or one branch end, in time order.
type simEvent struct {
	at     time.Duration
	branch Branch
	tokens []int32 // nil for an end
}

type simAgent struct {
	id        string
	version   uint64
	ctx       []int32
	turnsLeft int
	parent    *simAgent // nil for a root
	children  int       // live sub-agents; a parent waits for them
	resumeAt  time.Duration
}

type simItem struct {
	at  time.Duration
	seq int
	a   *simAgent
}

type simQueue []simItem

func (q simQueue) Len() int { return len(q) }
func (q simQueue) Less(i, j int) bool {
	if q[i].at != q[j].at {
		return q[i].at < q[j].at
	}
	return q[i].seq < q[j].seq
}
func (q simQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *simQueue) Push(x any)   { *q = append(*q, x.(simItem)) }
func (q *simQueue) Pop() any {
	old := *q
	it := old[len(old)-1]
	*q = old[:len(old)-1]
	return it
}

// genTrace returns the events of shape s with the given seed. Each turn
// sends the branch's whole context, then appends 32 output tokens and a
// tool result. A context past compactAt is compacted: a new version of
// the system prompt, a fresh summary and the last 256 tokens. A sub-agent
// forks its parent's context, runs, and ends; the parent resumes after.
func genTrace(s simShape, seed uint64) []simEvent {
	r := rand.New(rand.NewPCG(seed, 181))
	next := int32(1)
	fresh := func(n int) []int32 {
		out := makeTokenSeq(n, next)
		next += int32(n)
		return out
	}
	system := fresh(512)
	var (
		events []simEvent
		q      simQueue
		seq    int
		ids    int
		roots  int
	)
	push := func(a *simAgent, at time.Duration) {
		seq++
		heap.Push(&q, simItem{at: at, seq: seq, a: a})
	}
	newAgent := func(parent *simAgent, base []int32, turns [2]int) *simAgent {
		ids++
		ctx := append(append([]int32(nil), base...), fresh(64+r.IntN(256))...)
		return &simAgent{id: fmt.Sprintf("a%d", ids), ctx: ctx, parent: parent, turnsLeft: turns[0] + r.IntN(turns[1]-turns[0])}
	}
	for ; roots < s.concurrent; roots++ {
		push(newAgent(nil, system, s.turns), uniform(r, 0, 10))
	}
	for q.Len() > 0 {
		it := heap.Pop(&q).(simItem)
		a, now := it.a, it.at
		if a.children > 0 {
			// Wait for sub-agents; the last one reschedules this agent.
			a.resumeAt = -1
			continue
		}
		if a.turnsLeft == 0 {
			events = append(events, simEvent{at: now, branch: Branch{ID: a.id}})
			if p := a.parent; p != nil {
				p.children--
				if p.children == 0 && p.resumeAt < 0 {
					p.resumeAt = 0
					push(p, now+s.gap(r))
				}
			} else if roots < s.roots {
				roots++
				push(newAgent(nil, system, s.turns), now+uniform(r, 0, 5))
			}
			continue
		}
		if len(a.ctx) > s.compactAt {
			a.version++
			tail := a.ctx[len(a.ctx)-256:]
			a.ctx = append(append(append([]int32(nil), system...), fresh(256)...), tail...)
		}
		events = append(events, simEvent{at: now, branch: Branch{ID: a.id, Version: a.version}, tokens: append([]int32(nil), a.ctx...)})
		a.turnsLeft--
		a.ctx = append(a.ctx, fresh(32)...)             // output
		a.ctx = append(a.ctx, fresh(64+r.IntN(448))...) // tool result
		if a.turnsLeft > 0 && a.parent == nil && r.Float64() < s.forkP {
			sub := newAgent(a, a.ctx, s.subTurns)
			a.children++
			push(sub, now+uniform(r, 0.1, 1))
		}
		push(a, now+s.gap(r))
	}
	return events
}

// simResult is the outcome of one replay.
type simResult struct {
	hit, total    int
	refViolations int // referenced blocks evicted while an unreferenced one stayed
}

func (r simResult) rate() float64 { return float64(r.hit) / float64(r.total) }

// replay runs events through a cache of the given capacity and order.
// With branches false it sends no branch metadata. With check set it
// verifies after each store that no referenced block was evicted while an
// unreferenced, unstored block stayed resident.
func replay(t *testing.T, events []simEvent, capacity int, order EvictionOrder, branches, check bool) simResult {
	t.Helper()
	c, err := NewPrefixBlockCache(DefaultPrefixBlockSize, capacity)
	if err != nil {
		t.Fatal(err)
	}
	c.SetEvictionOrder(order)
	epoch := time.Unix(0, 0)
	var now time.Duration
	c.SetClock(func() time.Time { return epoch.Add(now) })
	var res simResult
	for _, ev := range events {
		now = ev.at
		if ev.tokens == nil {
			if branches {
				c.EndBranch(ev.branch.ID)
			}
			continue
		}
		if branches {
			if err := c.AttachBranch(ev.branch, ev.tokens); err != nil {
				t.Fatalf("AttachBranch: %v", err)
			}
		}
		m := c.MatchPrompt(ev.tokens)
		res.hit += m.CachedTokens
		res.total += len(ev.tokens)
		var before map[uint64]int
		if check {
			before = residentRefs(c)
		}
		c.StoreBlocks(ev.tokens, len(ev.tokens))
		if check {
			res.refViolations += refViolations(c, before, ev.tokens)
		}
	}
	if branches && len(c.refs) != 0 {
		t.Fatalf("%d block counts held after every branch ended", len(c.refs))
	}
	return res
}

// residentRefs returns each resident block's hash and branch count.
func residentRefs(c *PrefixBlockCache) map[uint64]int {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make(map[uint64]int, len(c.byHash))
	for h := range c.byHash {
		out[h] = c.refs[h]
	}
	return out
}

// refViolations counts referenced blocks a store evicted while a block
// with no count, which the store neither matched nor wrote, stayed
// resident: a branch-aware order must evict that block first.
func refViolations(c *PrefixBlockCache, before map[uint64]int, tokens []int32) int {
	after := residentRefs(c)
	stored := make(map[uint64]bool)
	for _, h := range HashPrefixBlocks(tokens, c.BlockSize()) {
		stored[h] = true
	}
	spare := false
	for h, n := range after {
		if n == 0 && !stored[h] {
			if _, ok := before[h]; ok {
				spare = true
				break
			}
		}
	}
	if !spare {
		return 0
	}
	v := 0
	for h, n := range before {
		if _, ok := after[h]; !ok && n > 0 {
			v++
		}
	}
	return v
}

var simOrders = []struct {
	name  string
	order EvictionOrder
}{
	{"lru", nil},
	{"branch-lru", BranchLRUOrder{}},
	{"predicted-return", PredictedReturnOrder{}},
}

// TestBranchEvictionSimulation replays the synthetic shapes at several cache
// sizes under each order. It checks that no order beats the infinite-cache
// ceiling, that every order reaches it with room for every block, that the
// branch-aware orders never evict a referenced block while an unreferenced
// one stays, and that without branch metadata every order equals LRU.
// With -kvsim.report it logs the hit-rate table.
func TestBranchEvictionSimulation(t *testing.T) {
	sizes := []int{512}
	seeds := []uint64{1}
	if *kvsimReport {
		sizes = []int{128, 256, 512, 768, 1024, 1536, 2048}
		seeds = []uint64{4, 5, 6}
	}
	var report strings.Builder
	fmt.Fprintf(&report, "\n%-13s %4s %6s %8s %8s %8s %8s %10s %10s\n", "shape", "seed", "blocks", "ceiling", "lru", "br-lru", "pred-ret", "br-lost-%", "pr-lost-%")
	for _, s := range simShapes {
		for _, seed := range seeds {
			events := genTrace(s, seed)
			ceil := replay(t, events, 1<<17, nil, true, false)
			if ceil.hit == 0 {
				t.Fatalf("%s: ceiling has no hits", s.name)
			}
			for _, size := range append(sizes, 1<<17) {
				var rates [3]float64
				for i, o := range simOrders {
					// Without evictions there is nothing to check.
					res := replay(t, events, size, o.order, true, o.order != nil && size < 1<<17)
					if res.hit > ceil.hit {
						t.Errorf("%s/%d/%s: %d hit tokens above ceiling %d", s.name, size, o.name, res.hit, ceil.hit)
					}
					if size == 1<<17 && res.hit != ceil.hit {
						t.Errorf("%s/%s: unbounded cache hit %d, want ceiling %d", s.name, o.name, res.hit, ceil.hit)
					}
					if res.refViolations != 0 {
						t.Errorf("%s/%d/%s: %d referenced blocks evicted before unreferenced ones", s.name, size, o.name, res.refViolations)
					}
					if o.order != nil && seed == seeds[0] && size == sizes[0] {
						bare := replay(t, events, size, o.order, false, false)
						lru := replay(t, events, size, nil, false, false)
						if bare.hit != lru.hit {
							t.Errorf("%s/%d/%s without branches: %d hit tokens, LRU %d", s.name, size, o.name, bare.hit, lru.hit)
						}
					}
					rates[i] = res.rate()
				}
				if size == 1<<17 {
					continue
				}
				lost := func(r float64) float64 {
					gap := ceil.rate() - rates[0]
					if gap <= 0 {
						return 0
					}
					return 100 * (r - rates[0]) / gap
				}
				fmt.Fprintf(&report, "%-13s %4d %6d %8.4f %8.4f %8.4f %8.4f %10.1f %10.1f\n",
					s.name, seed, size, ceil.rate(), rates[0], rates[1], rates[2], lost(rates[1]), lost(rates[2]))
			}
		}
	}
	t.Log(report.String())
}
