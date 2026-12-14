// Copyright 2026 The Authors. All rights reserved.

package score

import (
	"math"
	"testing"
)

func TestCopyCacheProperDistributionAndCausality(t *testing.T) {
	const vocab = 32
	ids := []int32{
		1, 2, 3, 4, 5, 6, 7, 8, 9,
		1, 2, 3, 4, 5, 6, 7, 10, 11,
		1, 2, 3, 4, 5, 6, 7, 8,
	}
	cfg := DefaultCopyCacheConfig()
	st := newCopyCacheState(ids, cfg)

	// 1. Verify P_blend sums to 1.0 over the full vocabulary at every position t.
	pUniform := 1.0 / float64(vocab)
	for pos := 0; pos < len(ids); pos++ {
		lam, tot, dist := st.predictAt(pos)
		if lam < 0 || lam >= 1 {
			t.Fatalf("pos=%d invalid lambda=%v", pos, lam)
		}
		sum := 0.0
		for v := int32(0); v < vocab; v++ {
			pc := 0.0
			if tot > 0 {
				pc = dist[v] / tot
			}
			pb := (1.0-lam)*pUniform + lam*pc
			if pb < 0 {
				t.Fatalf("pos=%d v=%d negative prob %v", pos, v, pb)
			}
			sum += pb
		}
		if math.Abs(sum-1.0) > 1e-12 {
			t.Fatalf("pos=%d sum(P_blend) = %.15f, want 1.0", pos, sum)
		}
		st.observe(pos)
	}

	// 2. Verify CopyCacheLogits and ApplyCopyCacheWindow match to <1e-5 bits.
	logits := make([]float32, len(ids)*vocab)
	for pos := 0; pos < len(ids); pos++ {
		logits[pos*vocab+int((ids[pos]+3)%vocab)] = 1.5
	}
	posStart := 0
	targets := ids[1:]
	baseBits, err := BitsOf(logits[:len(targets)*vocab], vocab, targets)
	if err != nil {
		t.Fatalf("BitsOf(base): %v", err)
	}
	winBits := ApplyCopyCacheWindow(ids, posStart, baseBits, cfg)
	ccLogits := CopyCacheLogits(ids, logits, vocab, cfg)
	logitBits, err := BitsOf(ccLogits[:len(targets)*vocab], vocab, targets)
	if err != nil {
		t.Fatalf("BitsOf(ccLogits): %v", err)
	}
	for i := range winBits {
		if diff := math.Abs(winBits[i] - logitBits[i]); diff > 1e-5 {
			t.Errorf("pos=%d ApplyCopyCacheWindow=%v != CopyCacheLogits=%v (diff=%v)", i, winBits[i], logitBits[i], diff)
		}
	}
	// Position 11 in targets (= ids[12] = 4 after matching [1,2,3]) must strictly improve.
	if !(winBits[11] < baseBits[11]-0.3) {
		t.Errorf("expected copy gain at target 11: got=%v base=%v", winBits[11], baseBits[11])
	}

	// 3. Verify window-boundedness: tokens before window start have zero effect.
	// Build a 2-window sequence where pattern appears ONLY in window 0 (before window 1's Lo).
	base := &byteModel{ctx: 16}
	prefix := "ABCDEFGHIJKL____" // 16 bytes
	suffix := "0123456789abcdefABCDEFGHIJKL"
	allIDs, _ := base.Tokenize(prefix + suffix)
	baseAll, ccAll, err := tokenBitsWithCopyCache(base, allIDs, 16, cfg)
	if err != nil {
		t.Fatalf("tokenBitsWithCopyCache: %v", err)
	}
	// At the final "ABCDEFGHIJKL" (indices >= 32), window [24:44] does NOT contain prefix [0:12],
	// so copy-cache must NOT copy from [0:12] and ccAll must equal baseAll there.
	for i := 32; i < len(allIDs); i++ {
		if ccAll[i] != baseAll[i] {
			t.Fatalf("window-bound violation at i=%d: cc=%v != base=%v (leaked across window boundary)", i, ccAll[i], baseAll[i])
		}
	}

	// 4. Black-box CausalCheck on CopyCacheModel (both Logits and CausalChecker paths).
	for _, tc := range []struct {
		name string
		m    Model
	}{
		{"logits_path", NewCopyCacheModel(&byteModel{ctx: 32}, cfg)},
		{"fast_causal_path", NewCopyCacheModel(&fastByteModel{byteModel: &byteModel{ctx: 32}}, cfg)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := CausalCheck(tc.m, ids, 4, 1e-3, 0, 32)
			if err != nil {
				t.Fatalf("CausalCheck: %v", err)
			}
			if !cr.OK || cr.MaxDiff != 0 {
				t.Fatalf("expected CausalCheck OK with MaxDiff=0, got ok=%v max_diff=%v", cr.OK, cr.MaxDiff)
			}
		})
	}

	// 5. RED mutation test: deliberate future-peek mutant MUST trip CausalCheck on both paths.
	leakyCfg := cfg
	leakyCfg.leakFuture = true
	for _, tc := range []struct {
		name string
		m    Model
	}{
		{"leaky_logits_path", NewCopyCacheModel(&byteModel{ctx: 32}, leakyCfg)},
		{"leaky_fast_causal_path", NewCopyCacheModel(&fastByteModel{byteModel: &byteModel{ctx: 32}}, leakyCfg)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := CausalCheck(tc.m, ids, 4, 1e-3, 0, 32)
			if err != nil {
				t.Fatalf("CausalCheck(leaky): %v", err)
			}
			if cr.OK {
				t.Fatalf("expected leaky copy-cache mutant to FAIL CausalCheck, got OK (max_diff=%v)", cr.MaxDiff)
			}
		})
	}
}
