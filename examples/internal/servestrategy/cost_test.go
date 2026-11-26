package servestrategy

import (
	"errors"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

// A convWorkload is a fuzzed workload: conversations whose prompts only
// grow, some sharing an opening, replayed in the order they were drawn.
type convWorkload struct {
	w     Workload
	convs [][]int32 // each conversation's current context
	slots int
	next  int32 // the next fresh token id
}

func (c *convWorkload) fresh(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		c.next++
		out[i] = c.next
	}
	return out
}

// TestCachedTokensWithinIdeal is a differential test of the prefix-cache
// replay against agenttrace's ideal cache (one infinite registry): no
// request may be served more cached tokens than an infinite cache that
// saw every earlier prompt could serve, the real block pool made
// unbounded serves exactly that, every hit is 16-token aligned
// and leaves a suffix token, and with the cache off nothing is a hit.
func TestCachedTokensWithinIdeal(t *testing.T) {
	m := fuzztape.Machine[*convWorkload]{
		Init: func(ft *fuzztape.T) *convWorkload {
			c := &convWorkload{slots: 1 + ft.IntN(8)}
			c.w.Concurrency = 1 + ft.IntN(8)
			return c
		},
		Ops: []fuzztape.Op[*convWorkload]{
			{Name: "open", Apply: func(ft *fuzztape.T, c *convWorkload) {
				n := 1 + ft.IntN(80)
				var ctx []int32
				if len(c.convs) > 0 && ft.Bool() {
					// Share another conversation's opening.
					src := c.convs[ft.IntN(len(c.convs))]
					ctx = append(ctx, src[:min(len(src), ft.IntN(len(src)+1))]...)
				}
				ctx = append(ctx, c.fresh(n)...)
				c.convs = append(c.convs, ctx)
				c.w.Requests = append(c.w.Requests, Request{Conversation: len(c.convs) - 1, Prompt: ctx, OutputTokens: 1})
			}},
			{Name: "turn", When: func(c *convWorkload) bool { return len(c.convs) > 0 }, Apply: func(ft *fuzztape.T, c *convWorkload) {
				i := ft.IntN(len(c.convs))
				ctx := append(append([]int32(nil), c.convs[i]...), c.fresh(1+ft.IntN(40))...)
				c.convs[i] = ctx
				c.w.Requests = append(c.w.Requests, Request{Conversation: i, Prompt: ctx, OutputTokens: 1})
			}},
			{Name: "retry", When: func(c *convWorkload) bool { return len(c.convs) > 0 }, Apply: func(ft *fuzztape.T, c *convWorkload) {
				// Resend a conversation's context unchanged: a full hit
				// must still leave a token to prefill.
				i := ft.IntN(len(c.convs))
				c.w.Requests = append(c.w.Requests, Request{Conversation: i, Prompt: c.convs[i], OutputTokens: 1})
			}},
		},
		Check: func(ft *fuzztape.T, c *convWorkload) {
			s := Baseline()
			s.Slots = c.slots
			off, err := CachedTokens(s, c.w)
			if err != nil {
				ft.Fatalf("cache off: %v", err)
			}
			s.Prefix = "block"
			hits, err := CachedTokens(s, c.w)
			if err != nil {
				ft.Fatalf("cache on: %v", err)
			}
			blocks := 1
			for _, r := range c.w.Requests {
				blocks += len(r.Prompt)/prefixBlockTokens + 1
			}
			pool, err := PoolCachedTokens(s, c.w, blocks)
			if err != nil {
				ft.Fatalf("pool: %v", err)
			}
			tiny, err := PoolCachedTokens(s, c.w, 2)
			if err != nil {
				ft.Fatalf("tiny pool: %v", err)
			}
			for i, h := range tiny {
				if h > 2*prefixBlockTokens {
					ft.Fatalf("request %d: a 2-block pool served %d tokens", i, h)
				}
			}
			reg, err := agenttrace.NewRegistry(prefixBlockTokens)
			if err != nil {
				ft.Fatalf("%v", err)
			}
			for i, r := range c.w.Requests {
				p := make([]int, len(r.Prompt))
				for j, v := range r.Prompt {
					p[j] = int(v)
				}
				ideal := reg.Match(p)
				reg.Insert(p)
				switch h := hits[i]; {
				case off[i] != 0:
					ft.Fatalf("request %d: %d cached tokens with the cache off", i, off[i])
				case pool[i] != ideal:
					// An unbounded pool replayed in trace order is the
					// ideal cache.
					ft.Fatalf("request %d: unbounded pool %d cached, ideal cache %d", i, pool[i], ideal)
				case h > ideal:
					ft.Fatalf("request %d (conversation %d, %d tokens): %d cached, ideal cache %d", i, r.Conversation, len(r.Prompt), h, ideal)
				case h%prefixBlockTokens != 0 || (h > 0 && h >= len(r.Prompt)):
					ft.Fatalf("request %d: %d cached of %d tokens", i, h, len(r.Prompt))
				}
			}
		},
		MaxOps: 24,
	}
	runAllOps(t, m, 300)
}

// TestPriceUnpriced checks that each setting the cost model cannot
// price on GB10 is reported, not priced.
func TestPriceUnpriced(t *testing.T) {
	w := shortWorkload(t, 8)
	b := Baseline()
	for _, c := range []struct {
		field string
		f     func(*Strategy)
	}{
		{"precision", func(s *Strategy) { s.Precision = "f32" }},
		{"weight_dtype", func(s *Strategy) { s.WeightDType = "fp8" }},
		{"kv", func(s *Strategy) { s.KV = "paged" }},
		{"green_decode_sms", func(s *Strategy) { s.GreenDecodeSMs = "24" }},
		{"untiled_attention", func(s *Strategy) { s.UntiledAttention = true }},
		{"stages", func(s *Strategy) { s.Stages = 2 }},
		{"pd_roles", func(s *Strategy) { s.PDRoles = "split" }},
		{"tensor_parallel", func(s *Strategy) { s.TensorParallel = 2 }},
		{"eviction", func(s *Strategy) { s.Prefix, s.Eviction = "block", "predicted-return" }},
	} {
		s := b
		c.f(&s)
		_, err := Price(s, w, GB10())
		var u *UnpricedError
		if !errors.As(err, &u) || u.Field != c.field {
			t.Errorf("%s: Price error %v, want unpriced %s", s, err, c.field)
		}
	}
}

// TestPriceBasis checks every cost term carries a basis, that step
// times on GB10 are [model] at best, and that a strategy with steps
// outside the model's measured envelope is [unverified].
func TestPriceBasis(t *testing.T) {
	w := shortWorkload(t, 48)
	in := Baseline()
	in.Prefix = "block"
	out := in
	out.ChunkRows, out.BurstPrefillTokens, out.MaxAllocRows = 1024, 1024, 1024
	for _, c := range []struct {
		s    Strategy
		want string
	}{{in, string(Model)}, {out, string(Unverified)}} {
		cost, err := Price(c.s, w, GB10())
		if err != nil {
			t.Fatal(err)
		}
		if string(cost.GoodputBasis) != c.want {
			t.Errorf("%s: goodput basis %s, want %s (extrapolated steps %d)", c.s, cost.GoodputBasis, c.want, cost.ExtrapolatedSteps)
		}
		for _, term := range cost.Terms {
			if !term.Basis.Valid() || term.Source == "" {
				t.Errorf("%s: term %s has basis %q source %q", c.s, term.Metric, term.Basis, term.Source)
			}
			if term.Basis == Measured {
				t.Errorf("%s: term %s claims [measured]: nothing here is measured on GB10", c.s, term.Metric)
			}
		}
	}
}
