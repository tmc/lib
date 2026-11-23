package tcgen05

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func i32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

func TestTCGen05PagedAttention(t *testing.T) {
	tests := []struct {
		name     string
		target   string
		ctaGroup int
		pingPong bool
		kvFormat WeightFormat
		tol      float64
		wantPTX  []string
	}{
		{
			name:     "sm100a_cta1_bf16_pingpong",
			target:   "sm_100a",
			ctaGroup: 1,
			pingPong: true,
			kvFormat: WeightBF16,
			tol:      1e-4,
			wantPTX: []string{
				"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
				"tcgen05.mma.cta_group::1",
				"tcgen05.ld.sync.aligned.32x32b.x1.b32",
				"tcgen05.st.sync.aligned.32x32b.x1.b32",
				"tcgen05.commit.cta_group::1",
				"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
			},
		},
		{
			name:     "sm100a_cta2_bf16_pingpong",
			target:   "sm_100a",
			ctaGroup: 2,
			pingPong: true,
			kvFormat: WeightBF16,
			tol:      1e-4,
			wantPTX: []string{
				"__cluster_dims__(2, 1, 1)",
				"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32",
				"tcgen05.mma.cta_group::2",
				"tcgen05.commit.cta_group::2",
				"tcgen05.dealloc.cta_group::2.sync.aligned.b32",
			},
		},
		{
			name:     "sm103a_cta1_bf16_pingpong",
			target:   "sm_103a",
			ctaGroup: 1,
			pingPong: true,
			kvFormat: WeightBF16,
			tol:      1e-4,
			wantPTX: []string{
				"tcgen05.mma.cta_group::1",
				"eg_fa4_exp2_2x",
			},
		},
		{
			name:     "sm100a_cta1_nvfp4_pingpong",
			target:   "sm_100a",
			ctaGroup: 1,
			pingPong: true,
			kvFormat: WeightNVFP4,
			tol:      5e-2,
			wantPTX: []string{
				"tcgen05.cp.cta_group::1.32x128b",
				"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale",
			},
		},
		{
			name:     "sm100a_cta1_nvfp4",
			target:   "sm_100a",
			ctaGroup: 1,
			kvFormat: WeightNVFP4,
			tol:      5e-2,
			wantPTX: []string{
				"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale",
			},
		},
		{
			name:     "sm103a_cta1_nvfp4_scale_vec_4x",
			target:   "sm_103a",
			ctaGroup: 1,
			pingPong: true,
			kvFormat: WeightNVFP4,
			tol:      5e-2,
			wantPTX: []string{
				"tcgen05.cp.cta_group::1.32x128b",
				"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X",
				"scale_vec::4X",
			},
		},
		{
			name:     "sm103a_cta2_nvfp4_scale_vec_4x",
			target:   "sm_103a",
			ctaGroup: 2,
			pingPong: true,
			kvFormat: WeightNVFP4,
			tol:      5e-2,
			wantPTX: []string{
				"__cluster_dims__(2, 1, 1)",
				"tcgen05.cp.cta_group::2.32x128b",
				"tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X",
				"scale_vec::4X",
			},
		},
	}

	const (
		numQHeads  = 4
		numKVHeads = 2
		headDim    = 64
		pageSize   = 8
		maxPages   = 8
		seqLen     = 20 // spans 3 pages (8 + 8 + 4)
		totalPhys  = 6
	)
	pageTable := []int32{4, 1, 5, 0, 2, 3, 0, 0} // non-contiguous physical pages

	rng := rand.New(rand.NewPCG(2026, 901))
	q := make([]float32, numQHeads*headDim)
	kPages := make([]float32, totalPhys*pageSize*numKVHeads*headDim)
	vPages := make([]float32, totalPhys*pageSize*numKVHeads*headDim)
	for i := range q {
		q[i] = float32(rng.IntN(9)-4) * 0.125
	}
	for i := range kPages {
		kPages[i] = float32(rng.IntN(9)-4) * 0.125
	}
	for i := range vPages {
		vPages[i] = float32(rng.IntN(9)-4) * 0.125
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			kern := TCGen05PagedAttention{
				Name:       "fa4_" + tc.name,
				NumQHeads:  numQHeads,
				NumKVHeads: numKVHeads,
				HeadDim:    headDim,
				PageSize:   pageSize,
				MaxPages:   maxPages,
				SeqLen:     seqLen,
				Target:     tc.target,
				CTAGroup:   tc.ctaGroup,
				PingPong:   tc.pingPong,
				KVFormat:   tc.kvFormat,
			}

			// 1. Verify multi-page TMEM trace on target.
			trace := kern.TMEMTrace()
			sum, err := layout.VerifyTrace(layout.Target(tc.target), trace)
			if err != nil {
				t.Fatalf("VerifyTrace(%s) failed: %v", tc.target, err)
			}
			if sum.CTAs != tc.ctaGroup || sum.CTAGroup != tc.ctaGroup || sum.MMAs != 6 {
				t.Fatalf("unexpected trace summary: %+v", sum)
			}

			// 2. Verify PTX markers in CUDA().
			cudaSrc := kern.CUDA()
			for _, marker := range tc.wantPTX {
				if !strings.Contains(cudaSrc, marker) {
					t.Errorf("CUDA() missing marker %q", marker)
				}
			}

			// 3. Verify host emulation via cudahostemu.Run matches Reference.
			src := kern.Source()
			launch := fmt.Sprintf("%s_launch(q, k_pages, v_pages, page_table, out)", kern.Name)
			res := runEmu(t, src, launch,
				emuBuf{"q", "float", f32Bytes(q)},
				emuBuf{"k_pages", "float", f32Bytes(kPages)},
				emuBuf{"v_pages", "float", f32Bytes(vPages)},
				emuBuf{"page_table", "int32_t", i32Bytes(pageTable)},
				emuBuf{"out", "float", poison(4 * numQHeads * headDim)},
			)
			got := bytesF32(res["out"])
			want := kern.Reference(q, kPages, vPages, pageTable, seqLen)

			var maxDiff float64
			for i := range want {
				if math.IsNaN(float64(got[i])) {
					t.Fatalf("out[%d] is NaN (want %g)", i, want[i])
				}
				diff := math.Abs(float64(got[i]) - float64(want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				if diff > tc.tol {
					t.Fatalf("out[%d] = %g, want %g (diff %g > tol %g)", i, got[i], want[i], diff, tc.tol)
				}
			}
			t.Logf("%s: max abs diff vs float64 Reference = %g (tol %g)", tc.name, maxDiff, tc.tol)
		})
	}
}

func TestTCGen05MLAPagedAttention(t *testing.T) {
	tests := []struct {
		name     string
		target   string
		ctaGroup int
		pingPong bool
	}{
		{
			name:     "sm100a_cta1_pingpong",
			target:   "sm_100a",
			ctaGroup: 1,
			pingPong: true,
		},
		{
			name:     "sm103a_cta1_pingpong",
			target:   "sm_103a",
			ctaGroup: 1,
			pingPong: true,
		},
		{
			name:     "sm103a_cta2_pingpong",
			target:   "sm_103a",
			ctaGroup: 2,
			pingPong: true,
		},
	}

	const (
		numHeads   = 4
		kvLoRARank = 16
		ropeDim    = 8
		pageSize   = 8
		maxPages   = 8
		seqLen     = 19 // spans 3 pages (8 + 8 + 3)
		totalPhys  = 6
	)
	pageTable := []int32{3, 0, 5, 2, 1, 4, 0, 0} // non-contiguous physical pages

	rng := rand.New(rand.NewPCG(2026, 902))
	qAbsorbed := make([]float32, numHeads*kvLoRARank)
	qRope := make([]float32, numHeads*ropeDim)
	cKVPages := make([]float32, totalPhys*pageSize*kvLoRARank)
	kRopePages := make([]float32, totalPhys*pageSize*ropeDim)

	for i := range qAbsorbed {
		qAbsorbed[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range qRope {
		qRope[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range cKVPages {
		cKVPages[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range kRopePages {
		kRopePages[i] = float32(rng.NormFloat64() * 0.25)
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			kern := TCGen05MLAPagedAttention{
				Name:       "mla_" + tc.name,
				NumHeads:   numHeads,
				KVLoRARank: kvLoRARank,
				RoPEDim:    ropeDim,
				VHeadDim:   kvLoRARank,
				PageSize:   pageSize,
				MaxPages:   maxPages,
				SeqLen:     seqLen,
				Target:     tc.target,
				CTAGroup:   tc.ctaGroup,
				PingPong:   tc.pingPong,
			}

			// 1. Verify multi-page TMEM trace.
			trace := kern.TMEMTrace()
			sum, err := layout.VerifyTrace(layout.Target(tc.target), trace)
			if err != nil {
				t.Fatalf("VerifyTrace(%s) failed: %v", tc.target, err)
			}
			if sum.CTAs != tc.ctaGroup || sum.CTAGroup != tc.ctaGroup || sum.MMAs != 9 {
				t.Fatalf("unexpected MLA trace summary: %+v", sum)
			}

			// 2. Verify host emulation via cudahostemu.Run matches Reference within < 1e-4.
			src := kern.Source()
			launch := fmt.Sprintf("%s_launch(q_absorbed, q_rope, c_kv_pages, k_rope_pages, page_table, out)", kern.Name)
			res := runEmu(t, src, launch,
				emuBuf{"q_absorbed", "float", f32Bytes(qAbsorbed)},
				emuBuf{"q_rope", "float", f32Bytes(qRope)},
				emuBuf{"c_kv_pages", "float", f32Bytes(cKVPages)},
				emuBuf{"k_rope_pages", "float", f32Bytes(kRopePages)},
				emuBuf{"page_table", "int32_t", i32Bytes(pageTable)},
				emuBuf{"out", "float", poison(4 * numHeads * kvLoRARank)},
			)
			got := bytesF32(res["out"])
			want := kern.Reference(qAbsorbed, qRope, cKVPages, kRopePages, pageTable, seqLen)

			var maxDiff float64
			for i := range want {
				if math.IsNaN(float64(got[i])) {
					t.Fatalf("out[%d] is NaN (want %g)", i, want[i])
				}
				diff := math.Abs(float64(got[i]) - float64(want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				if diff >= 1e-4 {
					t.Fatalf("out[%d] = %g, want %g (diff %g >= 1e-4)", i, got[i], want[i], diff)
				}
			}
			t.Logf("%s: max abs diff vs float64 Reference = %g", tc.name, maxDiff)
		})
	}
}

func ExampleTCGen05PagedAttention() {
	attn := TCGen05PagedAttention{
		Name:       "fa4_paged_gqa",
		NumQHeads:  4,
		NumKVHeads: 2,
		HeadDim:    64,
		PageSize:   16,
		MaxPages:   8,
		SeqLen:     32,
		Target:     "sm_103a",
		CTAGroup:   2,
		PingPong:   true,
		KVFormat:   WeightNVFP4,
	}
	sum, err := layout.VerifyTrace(layout.SM103A, attn.TMEMTrace())
	fmt.Printf("err=%v ctas=%d group=%d mmas=%d copies=%d has_scale_vec_4x=%v\n",
		err, sum.CTAs, sum.CTAGroup, sum.MMAs, sum.Copies,
		strings.Contains(attn.CUDA(), "scale_vec::4X"))
	// Output:
	// err=<nil> ctas=2 group=2 mmas=4 copies=4 has_scale_vec_4x=true
}

func ExampleTCGen05MLAPagedAttention() {
	mla := TCGen05MLAPagedAttention{
		Name:       "fa4_mla_paged",
		NumHeads:   4,
		KVLoRARank: 16,
		RoPEDim:    8,
		VHeadDim:   16,
		PageSize:   16,
		MaxPages:   8,
		SeqLen:     32,
		Target:     "sm_103a",
		CTAGroup:   1,
		PingPong:   true,
	}
	sum, err := layout.VerifyTrace(layout.SM103A, mla.TMEMTrace())
	fmt.Printf("err=%v ctas=%d group=%d mmas=%d grid=%v block=%v\n",
		err, sum.CTAs, sum.CTAGroup, sum.MMAs, mla.Grid(), mla.Block())
	// Output:
	// err=<nil> ctas=1 group=1 mmas=6 grid=[1 1 1] block=[288 1 1]
}

// TestFA4CopiesBothScales checks that the FlashAttention-4 scale copy writes
// the K scales to the TMEM column eg_tmem_mma_s_nvfp4 reads them from.
// Without the K copy the MMA reads unwritten TMEM as its B scales.
func TestFA4CopiesBothScales(t *testing.T) {
	const guard = "#ifdef __CUDA_ARCH__"
	mma := hwArm(t, fa4DevicePrelude, "eg_tmem_mma_s_nvfp4", guard)
	if !strings.Contains(mma, "sfb_taddr = scale_taddr + 16u") {
		t.Fatalf("eg_tmem_mma_s_nvfp4 no longer reads K scales at scale_taddr + 16u:\n%s", mma)
	}
	cp := hwArm(t, fa4DevicePrelude, "eg_tmem_cp_scales_group", guard)
	if strings.Contains(cp, "(void)local_k_scales") {
		t.Errorf("scale copy discards local_k_scales:\n%s", cp)
	}
	for _, want := range []string{"local_q_scales", "local_k_scales", "scale_taddr + 16u"} {
		if !strings.Contains(cp, want) {
			t.Errorf("scale copy hardware arm does not use %q:\n%s", want, cp)
		}
	}
	for _, op := range []string{"tcgen05.cp.cta_group::1.32x128b.warpx4", "tcgen05.cp.cta_group::2.32x128b.warpx4"} {
		if n := strings.Count(cp, op); n < 2 {
			t.Errorf("scale copy issues %d %s sites, want one for Q and one for K", n, op)
		}
	}
}

func TestTCGen05AttentionCheck(t *testing.T) {
	tests := []struct {
		name    string
		check   func() error
		wantErr string
	}{
		{"paged defaults", TCGen05PagedAttention{}.Check, ""},
		{"paged llama 8b nvfp4", TCGen05PagedAttention{NumQHeads: 32, NumKVHeads: 8, HeadDim: 128, KVFormat: WeightNVFP4}.Check, ""},
		{"paged head dim 256", TCGen05PagedAttention{NumQHeads: 8, NumKVHeads: 1, HeadDim: 256}.Check, ""},
		{"paged bad group", TCGen05PagedAttention{NumQHeads: 12, NumKVHeads: 8}.Check, "12 query heads over 8 KV heads"},
		// norm defaults the query heads to 4 and would then replace 3 KV
		// heads by 4; Check must refuse the 4/3 asked for.
		{"paged default query heads over 3", TCGen05PagedAttention{NumKVHeads: 3}.Check, "4 query heads over 3 KV heads"},
		{"paged default query heads over 2", TCGen05PagedAttention{NumKVHeads: 2}.Check, ""},
		{"paged default query heads over 4", TCGen05PagedAttention{NumKVHeads: 4}.Check, ""},
		{"paged 8 query heads, default KV heads", TCGen05PagedAttention{NumQHeads: 8}.Check, ""},
		{"paged negative KV heads", TCGen05PagedAttention{NumQHeads: 8, NumKVHeads: -2}.Check, "8 query heads over -2 KV heads"},
		{"paged negative query heads", TCGen05PagedAttention{NumQHeads: -8}.Check, "-8 query heads"},
		{"paged hilo KV", TCGen05PagedAttention{KVFormat: WeightBF16HiLo}.Check, "KV format bf16hilo"},
		{"paged sm_90a", TCGen05PagedAttention{Target: "sm_90a"}.Check, `target "sm_90a"`},
		{"paged sm_103a", TCGen05PagedAttention{Target: "sm_103a", CTAGroup: 2}.Check, ""},
		{"paged CTA group 3", TCGen05PagedAttention{CTAGroup: 3}.Check, "CTA group 3"},
		{"paged head dim 512", TCGen05PagedAttention{NumQHeads: 8, NumKVHeads: 8, HeadDim: 512}.Check, "head dim 512"},
		{"paged smem", TCGen05PagedAttention{NumQHeads: 8, NumKVHeads: 8, HeadDim: 256}.Check, "above the 232448-byte opt-in limit"},
		{"mla defaults", TCGen05MLAPagedAttention{}.Check, ""},
		{"mla rank 256", TCGen05MLAPagedAttention{NumHeads: 16, KVLoRARank: 256, RoPEDim: 64}.Check, ""},
		{"mla deepseek", TCGen05MLAPagedAttention{NumHeads: 16, KVLoRARank: 512, RoPEDim: 64}.Check, "latent rank 512"},
		{"mla negative heads", TCGen05MLAPagedAttention{NumHeads: -1}.Check, "negative"},
		{"mla sm_120a", TCGen05MLAPagedAttention{Target: "sm_120a"}.Check, `target "sm_120a"`},
		{"mla CTA group 4", TCGen05MLAPagedAttention{CTAGroup: 4}.Check, "CTA group 4"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.check()
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("Check() = %v, want nil", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("Check() = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}
