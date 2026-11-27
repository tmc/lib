package tcgen05

import (
	"strings"
	"testing"
)

// TestUMMAGEMMStageReleaseAfterWarpSync checks that the MMA warp reconverges
// between its all-lane wait on full[s] and lane 0's commit to empty[s].
// Without that __syncwarp, lane 0 can release the stage while a lane still
// polls full[s]; once KT > S the barrier returns to the same parity two phases
// later and that lane spins forever.
func TestUMMAGEMMStageReleaseAfterWarpSync(t *testing.T) {
	ep := func(args ...string) (string, error) { return args[0], nil }
	params := []string{"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b", "float* __restrict__ out"}
	tests := []struct {
		name string
		opts CUDALowerUMMAGEMMOpts
	}{
		{"bf16_prefill", CUDALowerUMMAGEMMOpts{Name: "k", N: 256, K: 192, Weight: clWeightBF16, Out: clF32, EpilogueCUDA: ep, BN: 128, Stages: 2, Params: params}},
		{"bf16_decode", CUDALowerUMMAGEMMOpts{Name: "k", N: 256, K: 256, Weight: clWeightBF16, Out: clF32, EpilogueCUDA: ep, MaxM: 16, Stages: 2, Params: params}},
		{"nvfp4_prefill", CUDALowerUMMAGEMMOpts{Name: "k", N: 128, K: 768, Weight: clWeightNVFP4, Out: clF32, EpilogueCUDA: ep, BN: 128, Stages: 2, Params: params}},
		{"nvfp4_decode", CUDALowerUMMAGEMMOpts{Name: "k", N: 128, K: 512, Weight: clWeightNVFP4, Out: clF32, EpilogueCUDA: ep, MaxM: 2, Stages: 2, Params: params}},
	}
	const (
		wait   = "eg_umma_bar_wait(&full[s]"
		commit = "eg_umma_commit(&empty[s])"
		lane0  = "if (lane == 0) {"
		sync   = "__syncwarp()"
	)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src, err := tt.opts.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if n := strings.Count(src, wait); n != 1 {
				t.Fatalf("%d occurrences of %q, want 1", n, wait)
			}
			if n := strings.Count(src, commit); n != 1 {
				t.Fatalf("%d occurrences of %q, want 1", n, commit)
			}
			w := strings.Index(src, wait)
			c := strings.Index(src, commit)
			if c < w {
				t.Fatalf("%q precedes %q", commit, wait)
			}
			// The sync must run on all lanes, so before the lane-0 block.
			l := strings.LastIndex(src[:c], lane0)
			if l < w {
				t.Fatalf("no %q between the full[s] wait and the empty[s] commit", lane0)
			}
			if !strings.Contains(src[w:l], sync) {
				t.Errorf("no %s between the full[s] wait and the lane-0 block that commits empty[s]:\n%s", sync, src[w:c+len(commit)])
			}
		})
	}
}
