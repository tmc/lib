//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// readSlotKV returns the bf16 K and V of slot's first n positions, in
// every layer, as the serve step addresses them.
func readSlotKV(b *serveBackend, slot, n int) (k, v []uint16, err error) {
	s := b.step
	kvDim := s.kvLayout.Heads * s.kvLayout.HeadDim
	err = s.dev.WithContext(func() error {
		for layer := range s.kvLayout.Layers {
			off64, err := s.kvLayout.Index(slot, layer, 0, 0)
			if err != nil {
				return err
			}
			off := int(off64)
			kl, vl := make([]uint16, n*kvDim), make([]uint16, n*kvDim)
			if err := s.kCache.Slice(off, off+n*kvDim).CopyToHost(kl); err != nil {
				return err
			}
			if err := s.vCache.Slice(off, off+n*kvDim).CopyToHost(vl); err != nil {
				return err
			}
			k, v = append(k, kl...), append(v, vl...)
		}
		return nil
	})
	return k, v, err
}

// suffix returns positions [lo, hi) of every layer of kv, which
// readSlotKV read for hi positions.
func suffix(kv []uint16, lo, hi int, b *serveBackend) []uint16 {
	kvDim := b.step.kvLayout.Heads * b.step.kvLayout.HeadDim
	var out []uint16
	for layer := range b.step.kvLayout.Layers {
		base := layer * hi * kvDim
		out = append(out, kv[base+lo*kvDim:base+hi*kvDim]...)
	}
	return out
}

// kvDiff counts the elements where a and b differ in bits and returns
// the largest absolute difference of their bf16 values.
func kvDiff(a, b []uint16) (n int, maxAbs float64) {
	f := func(x uint16) float64 { return float64(math.Float32frombits(uint32(x) << 16)) }
	for i := range a {
		if a[i] != b[i] {
			n++
			maxAbs = max(maxAbs, math.Abs(f(a[i])-f(b[i])))
		}
	}
	return n, maxAbs
}

// TestServePrefixRestoredKVBitIdentical compares the KV a prefix cache
// hit restores into a slot with KV computed fresh, without the cache,
// for the same tokens:
//
//   - with the chunk boundaries the stored blocks were computed with
//     (the first request's own prefill), the restored KV must be bit
//     identical: anything else is KV that is not the request's prefix;
//   - with the chunk boundaries of a fresh prefill of the second
//     request, which differ from the stored ones when S was sent alone,
//     any difference is reported, as the numerics of a different step
//     shape, and so is any difference in the suffix the hit computed;
//   - a cache-off prefill whose chunk ends where the hit ended must give
//     KV bit identical to the hit's at every position, suffix included;
//   - a corrupted pool block must make the restored KV differ, or the
//     comparison has no power.
//
// Each case has a shared prefix S and prompts A = S X and B = S Y. A runs
// first with the cache on and stores S's blocks; its slot's KV is then
// invalidated, so B restores S from the pool rather than reusing A's
// slot in place.
func TestServePrefixRestoredKVBitIdentical(t *testing.T) {
	path := requirePrefixCacheNativeGate(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 4096
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}
	backend := func(t *testing.T, cache bool) *serveBackend {
		t.Helper()
		mgr, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
			"serve.slots": 4, "serve.max_active": 4, "serve.prefix_cache": cache,
		}})
		if err != nil {
			t.Fatal(err)
		}
		c := cfg
		c.Settings = mgr
		b, err := newTestServeBackend(t, eng, c, 4)
		if err != nil {
			t.Fatal(err)
		}
		if err := b.setSettings(mgr); err != nil {
			b.Close()
			t.Fatal(err)
		}
		return b
	}
	prefill := func(t *testing.T, b *serveBackend, id string, tokens []int32) int {
		t.Helper()
		st := &continuousbatch.State{ID: id, PromptTokenIDs: tokens}
		if _, err := b.Prefill(context.Background(), st); err != nil {
			t.Fatalf("Prefill(%s): %v", id, err)
		}
		seq, ok := st.KV.(serveSequence)
		if !ok {
			t.Fatalf("%s: KV is %T", id, st.KV)
		}
		b.Release(st)
		return seq.slot
	}
	tokens := func(base, n int) []int32 {
		x := make([]int32, n)
		for i := range x {
			x[i] = int32(200 + (base+i*17)%4000)
		}
		return x
	}
	bos := int32(eng.mCfg.BOSTokenID)
	for _, tt := range []struct {
		name         string
		prefix, tail int
		// alone sends S itself as A, as the 3049-token divergence's
		// warm-up did, so that the stored blocks' last chunk ends at
		// S's end and a fresh prefill of B chunks S differently.
		alone bool
	}{
		// One prefill chunk: S and its continuation in one step.
		{"one chunk", 128, 16, false},
		// Prompts longer than a 512-row chunk: A's chunks end at 512 and
		// 1024, B's resume at 1040.
		{"chunked", 1040, 600, false},
		// S's last chunk is [2560,3040) when stored and [2560,3072) in a
		// fresh prefill of B.
		{"stored alone", 3040, 600, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := append([]int32{bos}, tokens(0, tt.prefix-1)...)
			a := append(append([]int32(nil), s...), tokens(7, tt.tail)...)
			if tt.alone {
				a = s
			}
			bp := append(append([]int32(nil), s...), tokens(13, tt.tail)...)
			n := tt.prefix

			on := backend(t, true)
			defer on.Close()
			slotA := prefill(t, on, "A", a)
			on.invalidateSlotKV(slotA)
			hits0, _, _ := on.servePrefixTokenCounters()
			slotB := prefill(t, on, "B", bp)
			hits1, _, _ := on.servePrefixTokenCounters()
			if hits1-hits0 < uint64(n/servePrefixBlockTokens*servePrefixBlockTokens) {
				t.Fatalf("B hit %d prefix tokens, want %d", hits1-hits0, n)
			}
			rk, rv, err := readSlotKV(on, slotB, n)
			if err != nil {
				t.Fatal(err)
			}
			// All of B's positions, for the suffix the hit computed.
			bk, bv, err := readSlotKV(on, slotB, len(bp)-1)
			if err != nil {
				t.Fatal(err)
			}

			off := backend(t, false)
			defer off.Close()
			fk, fv, err := readSlotKV(off, prefill(t, off, "A-fresh", a), n)
			if err != nil {
				t.Fatal(err)
			}
			nk, mk := kvDiff(rk, fk)
			nv, mv := kvDiff(rv, fv)
			t.Logf("restored vs fresh A (same boundaries): K %d of %d differ (max %g), V %d differ (max %g)", nk, len(rk), mk, nv, mv)
			if nk != 0 || nv != 0 {
				t.Errorf("restored KV is not bit identical to a fresh prefill of the same tokens with the same chunk boundaries")
			}
			slotBF := prefill(t, off, "B-fresh", bp)
			gk, gv, err := readSlotKV(off, slotBF, n)
			if err != nil {
				t.Fatal(err)
			}
			nk, mk = kvDiff(rk, gk)
			nv, mv = kvDiff(rv, gv)
			t.Logf("restored vs fresh B (B's boundaries): K %d of %d differ (max %g), V %d differ (max %g)", nk, len(rk), mk, nv, mv)
			// The suffix after the hit runs in a step that starts at the
			// prefix's end, where a fresh prefill's chunks start elsewhere;
			// its KV may differ in rounding. Reported, not judged. The
			// last prompt token's KV is written by the step that samples,
			// so it is left out on both sides.
			hk, hv, err := readSlotKV(off, slotBF, len(bp)-1)
			if err != nil {
				t.Fatal(err)
			}
			sk, sv := suffix(bk, n, len(bp)-1, on), suffix(hk, n, len(bp)-1, on)
			nk, mk = kvDiff(sk, sv)
			tk, tv := suffix(bv, n, len(bp)-1, on), suffix(hv, n, len(bp)-1, on)
			nv, mv = kvDiff(tk, tv)
			t.Logf("B's suffix [%d,%d) after a hit vs fresh: K %d of %d differ (max %g), V %d differ (max %g)", n, len(bp)-1, nk, len(sk), mk, nv, mv)

			// The split reference: no cache, B's prefill chunk ending
			// where the hit ended, so its suffix runs in steps of the
			// hit's shape. Every position must be bit identical.
			ref := backend(t, false)
			defer ref.Close()
			ref.splits = map[string]int{promptKey(&continuousbatch.State{PromptTokenIDs: bp}): n}
			xk, xv, err := readSlotKV(ref, prefill(t, ref, "B-split", bp), len(bp)-1)
			if err != nil {
				t.Fatal(err)
			}
			nk, mk = kvDiff(bk, xk)
			nv, mv = kvDiff(bv, xv)
			t.Logf("B [0,%d) after a hit vs the split reference: K %d of %d differ (max %g), V %d differ (max %g)", len(bp)-1, nk, len(bk), mk, nv, mv)
			if nk != 0 || nv != 0 {
				t.Errorf("KV after a prefix hit is not bit identical to a cache-off prefill split at the hit's end")
			}

			// Positive control: corrupt every pool block A stored.
			bad := backend(t, true)
			defer bad.Close()
			bad.invalidateSlotKV(prefill(t, bad, "A", a))
			for i := range n / servePrefixBlockTokens {
				if err := bad.corruptPrefixPoolSlotKV(i); err != nil {
					t.Fatal(fmt.Errorf("corrupt pool block %d: %w", i, err))
				}
			}
			ck, _, err := readSlotKV(bad, prefill(t, bad, "B", bp), n)
			if err != nil {
				t.Fatal(err)
			}
			if nc, _ := kvDiff(ck, fk); nc == 0 {
				t.Errorf("corrupted pool blocks restored KV identical to a fresh prefill: the comparison has no power")
			}
		})
	}
}
