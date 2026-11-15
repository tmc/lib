package cudalower

import (
	"crypto/sha256"
	"fmt"
	"testing"
)

// pinDigests generates every valid SkinnyGEMM in a grid over the options
// the K remainder change touched (weight format, x and out dtypes, split
// K, prefetch, GLU, fault skip, rows per block), each at a K that is a
// multiple of 32·chunk·SplitK, and returns per weight format the number
// of valid kernels and a SHA-256 over their names and sources in order.
func pinDigests() map[string]string {
	type sum struct {
		n int
		h []byte
	}
	sums := map[string]*sum{}
	for _, wf := range []WeightFormat{WeightBF16, WeightBF16HiLo, WeightNVFP4} {
		h := sha256.New()
		n := 0
		for _, x := range []DType{BF16, F32} {
			for _, out := range []DType{BF16, F32} {
				for _, split := range []int{1, 4} {
					for _, mult := range []int{1, 4} {
						for _, pf := range []int{0, 2, 8} {
							for _, glu := range []bool{false, true} {
								for _, fault := range []bool{false, true} {
									for _, rows := range []int{2, 4} {
										g := SkinnyGEMM{
											N: 64, K: 32 * wf.chunk() * split * mult, MaxM: 4,
											Weight: wf, X: x, Out: out, SplitK: split, Prefetch: pf,
											GLU: glu, FaultSkip: fault, RowsPerBlock: rows, Warps: 4,
										}
										if glu {
											g.Epilogue = MustLambda("(mul (silu $0) $1)")
										}
										g.Name = fmt.Sprintf("pin_x%v_o%v_s%d_k%d_p%d_g%v_f%v_r%d", x, out, split, g.K, pf, glu, fault, rows)
										src, err := g.Source()
										if err != nil {
											continue
										}
										fmt.Fprintf(h, "%s\n%s\n", g.Name, src)
										n++
									}
								}
							}
						}
					}
				}
			}
		}
		sums[wf.String()] = &sum{n, h.Sum(nil)}
	}
	m := map[string]string{}
	for k, s := range sums {
		m[k] = fmt.Sprintf("%d %x", s.n, s.h)
	}
	return m
}

// TestSkinnyGEMMSourcePin checks that, at every K the 16-byte steps
// cover, the generated source is byte-identical to the source generated
// before the K remainder was added (the digests were recorded from the
// parent commit's generator).
func TestSkinnyGEMMSourcePin(t *testing.T) {
	want := map[string]string{
		"bf16":     "384 8948ca080dce3a540e6522220b224aecd0484c24a9863c7e31e8f73b31765080",
		"bf16hilo": "384 933c380d84b68dc76306361bfd65c1c221bb8c4acbbfef846a984a689f922672",
		"nvfp4":    "384 43bcb15245ca5596287e4eba02124e2c16420313ae75a295a0024d4a48ebf5bf",
	}
	got := pinDigests()
	for k, w := range want {
		if got[k] != w {
			t.Errorf("%s: got %s, want %s", k, got[k], w)
		}
	}
	if len(got) != len(want) {
		t.Errorf("got %d weight formats, want %d", len(got), len(want))
	}
}
