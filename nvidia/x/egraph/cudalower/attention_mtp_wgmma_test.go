package cudalower

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestMTPWGMMAShapes runs the WGMMA MTP attention kernel under the host
// emulator against [MTPPagedAttention.Reference] on the shapes the tree
// builds (specdecode's flight buckets) and on head dimensions that
// exercise one, partial and two swizzle atoms, unswizzled tiles, a gate
// and a softcap. Every shape runs with the default causal mask and with
// an explicit draft mask. No sm_90a device runs these kernels in CI, so
// this is their numerical coverage.
func TestMTPWGMMAShapes(t *testing.T) {
	parallelTest(t)
	tree4, err := TreeDraftMask([]int{-1, 0, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		a       MTPPagedAttention
		seqlens []int32
		mask    []uint64 // per sequence; nil is causal without draft column 0 past row 0
		scale   float32
	}{
		{MTPPagedAttention{Name: "wg_flight_q4", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 64, QTokensPerSeq: 4, KVFP8: true, Swizzle: true, WGMMA: true}, []int32{200, 4, 67}, tree4, 0.5},
		{MTPPagedAttention{Name: "wg_flight_q16", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 64, QTokensPerSeq: 16, KVFP8: true, Swizzle: true, WGMMA: true}, []int32{150, 16}, nil, 0.5},
		{MTPPagedAttention{Name: "wg_d64_gate_softcap", NumHeads: 4, KVHeads: 2, HeadDim: 64, PageSize: 16, MaxPages: 6, QTokensPerSeq: 4, KVFP8: true, Swizzle: true, WGMMA: true, Gate: true, Softcap: 30}, []int32{70, 25}, tree4, 0.5},
		{MTPPagedAttention{Name: "wg_d256_swz", NumHeads: 8, KVHeads: 1, HeadDim: 256, PageSize: 16, MaxPages: 5, QTokensPerSeq: 2, KVFP8: true, Swizzle: true, WGMMA: true}, []int32{70}, nil, 0.5},
		{MTPPagedAttention{Name: "wg_d256", NumHeads: 8, KVHeads: 1, HeadDim: 256, PageSize: 16, MaxPages: 5, QTokensPerSeq: 2, KVFP8: true, WGMMA: true}, []int32{70}, nil, 0.5},
		{MTPPagedAttention{Name: "wg_d160_swz", NumHeads: 8, KVHeads: 1, HeadDim: 160, PageSize: 16, MaxPages: 5, QTokensPerSeq: 2, KVFP8: true, Swizzle: true, WGMMA: true}, []int32{70}, nil, 0.5},
		{MTPPagedAttention{Name: "wg_d96_q8", NumHeads: 2, KVHeads: 1, HeadDim: 96, PageSize: 8, MaxPages: 20, QTokensPerSeq: 8, KVFP8: true, WGMMA: true}, []int32{130, 9}, nil, 1.0},
	}
	const bound = 3e-3
	for i, tc := range tests {
		t.Run(tc.a.Name, func(t *testing.T) {
			parallelTest(t)
			m := tc.mask
			if m == nil {
				m = CausalDraftMask(tc.a.QTokensPerSeq)
				for j := 1; j < len(m); j++ {
					m[j] &^= 1
				}
			}
			var mask []uint64
			for range tc.seqlens {
				mask = append(mask, m...)
			}
			for _, c := range []struct {
				name string
				mask []uint64
			}{{"causal", nil}, {"draft_mask", mask}} {
				t.Run(c.name, func(t *testing.T) {
					r := rand.New(rand.NewPCG(uint64(i+1), 77))
					q, kc := buildMTPTestCase(r, tc.a, tc.seqlens, c.mask, tc.scale)
					want, err := tc.a.Reference(q, kc)
					if err != nil {
						t.Fatal(err)
					}
					got := runMTPPaged(t, tc.a, q, kc)
					errRel := relErr(got, want)
					if errRel > bound || math.IsNaN(errRel) {
						t.Fatalf("relative L2 error %.4e > bound %.4e", errRel, bound)
					}
					t.Logf("relative L2 error %.4e (bound %.4e)", errRel, bound)
				})
			}
		})
	}
}
