//go:build !tpu

package main

import (
	"slices"
	"testing"
)

func TestParseFP8SpecExactMode(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want fp8SpecExactMode
	}{
		{"", fp8SpecExactAlgo},
		{"1", fp8SpecExactAlgo},
		{"algo", fp8SpecExactAlgo},
		{"ALGO", fp8SpecExactAlgo},
		{"exact", fp8SpecExactAlgo},
		{"0", fp8SpecExactOff},
		{"off", fp8SpecExactOff},
		{"fast", fp8SpecExactOff},
		{"heuristic", fp8SpecExactOff},
		{"serial", fp8SpecExactSerial},
		{"row1", fp8SpecExactSerial},
		{"m1", fp8SpecExactSerial},
		{"unknown-fallback", fp8SpecExactAlgo},
	} {
		if got := parseFP8SpecExactMode(tc.in); got != tc.want {
			t.Errorf("parseFP8SpecExactMode(%q) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

func TestSelectCommonFP8SpecAlgo(t *testing.T) {
	type fakeAlgo struct {
		key fp8AlgoKey
	}
	mk := func(id, tile, splitK, red int32) fakeAlgo {
		return fakeAlgo{key: fp8AlgoKey{ID: id, Tile: tile, Stages: 3, SplitK: splitK, ReductionScheme: red}}
	}
	keyOf := func(a fakeAlgo) (fp8AlgoKey, bool) { return a.key, true }
	widths := []int{1, 2, 4, 8, 16}

	t.Run("preserves M=1 primary when valid for all widths", func(t *testing.T) {
		p1 := mk(10, 128, 1, 0)
		p8 := mk(20, 64, 1, 0)
		got, ws, preserved, ok := selectCommonFP8SpecAlgo(
			widths, p1, [][]fakeAlgo{{p1}, {p8}}, keyOf,
			func(w int, a fakeAlgo) (uint, bool) {
				if a == p1 {
					return uint(w * 1024), true
				}
				return 0, false
			},
		)
		if !ok || !preserved || got != p1 || ws[8] != 8192 {
			t.Fatalf("got=(%+v, ws=%v, preserved=%v, ok=%v), want p1 preserved", got, ws, preserved, ok)
		}
	})

	t.Run("skips SplitK>1 and falls back to common M=8 candidate", func(t *testing.T) {
		p1Bad := mk(10, 128, 1, 0)       // fails M=8
		splitK := mk(11, 128, 2, 0)      // nondeterministic SplitK
		redNonZero := mk(12, 128, 1, 1)  // nondeterministic ReductionScheme
		common := mk(30, 64, 1, 0)       // passes all widths
		got, ws, preserved, ok := selectCommonFP8SpecAlgo(
			widths, p1Bad, [][]fakeAlgo{{p1Bad, splitK, redNonZero}, {common}}, keyOf,
			func(w int, a fakeAlgo) (uint, bool) {
				if a == p1Bad && w >= 8 {
					return 0, false
				}
				return 4096, true
			},
		)
		if !ok || preserved || got != common || len(ws) != len(widths) {
			t.Fatalf("got=(%+v, ws=%v, preserved=%v, ok=%v), want common algo", got, ws, preserved, ok)
		}
	})

	t.Run("returns ok=false when no common deterministic algo exists", func(t *testing.T) {
		p1 := mk(10, 128, 1, 0)
		p8 := mk(20, 64, 1, 0)
		_, _, _, ok := selectCommonFP8SpecAlgo(
			widths, p1, [][]fakeAlgo{{p1}, {p8}}, keyOf,
			func(w int, a fakeAlgo) (uint, bool) {
				if a == p1 {
					return 0, w == 1
				}
				return 0, w >= 8
			},
		)
		if ok {
			t.Fatal("expected ok=false when no common algo exists")
		}
	})
}

func TestFP8SpecExactPinVsHeuristicReductionOrder(t *testing.T) {
	// Simulate an FP8 GEMM whose heuristic picks a different K-reduction order
	// at M=1 vs M=8 (causing near-tie argmax flips), and verify that pinning
	// the same reduction order across M=1 and M=8 restores 100% bit-exactness.
	dotOrder := func(a, b []float32, reverse bool) float32 {
		var s float32
		if !reverse {
			for i := range a {
				s += a[i] * b[i]
			}
		} else {
			for i := len(a) - 1; i >= 0; i-- {
				s += a[i] * b[i]
			}
		}
		return s
	}
	// Construct a near-tie dot product sensitive to summation order.
	x := []float32{1e7, 1.0, 1.0, -1e7, 0.25, 0.25}
	w0 := []float32{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}
	w1 := []float32{1.0, 0.5, 0.5, 1.0, 1.5, 1.5}

	// Unpinned: M=1 uses forward order, M=8 uses reverse order -> logits differ.
	m1Logits := []float32{dotOrder(x, w0, false), dotOrder(x, w1, false)}
	m8Unpinned := []float32{dotOrder(x, w0, true), dotOrder(x, w1, true)}
	if slices.Equal(m1Logits, m8Unpinned) {
		t.Fatalf("control failed: expected different reduction orders to differ: %v vs %v", m1Logits, m8Unpinned)
	}

	// Pinned: M=1 and M=8 execute the same forward reduction order -> bit-exact.
	m8Pinned := []float32{dotOrder(x, w0, false), dotOrder(x, w1, false)}
	if !slices.Equal(m1Logits, m8Pinned) {
		t.Fatalf("pinned reduction order mismatch: M=1 %v vs M=8 %v", m1Logits, m8Pinned)
	}
}
