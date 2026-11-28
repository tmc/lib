package tcgen05

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that every tcgen05.ld and tcgen05.st the
// generators here emit passes the same taddr in every lane of the warp.
// PTX ISA 9.5 makes a per-lane taddr undefined behavior: the address is the
// base of the collective operation, and the lane each thread accesses is
// implied by its lane id. eg_tcgen05_ld_row, eg_tcgen05_st_row,
// eg_tmem_ld_cell, eg_tmem_st_cell, eg_tcgen05_ld_f32 and TCGen05LdRed's
// and TCGen05LdSpCompress's inline loads used to pass the thread's own row,
// 32*warp + lane, as the lane field, and fail this test. Their emulated
// paths read one cell per thread, so no emulated result could show it.
func TestTMEMAddressUniform(t *testing.T) {
	for _, tt := range tmemSources() {
		t.Run(tt.name, func(t *testing.T) {
			src, err := tt.src()
			if err != nil {
				t.Fatal(err)
			}
			n, bad, err := tmemaddr.CheckCUDA(src)
			if err != nil {
				t.Fatal(err)
			}
			if n == 0 {
				t.Fatal("source has no tcgen05.ld or tcgen05.st")
			}
			for _, s := range bad {
				t.Errorf("lane-dependent tensor memory address: %v", s)
			}
		})
	}

	t.Run("tmem megakernel", func(t *testing.T) {
		plan, err := BuildTMEMCrossLayerMegakernel(TMEMCrossLayerSpec{
			Name: "mega", Target: "sm_100a", NumLayers: 2, Tokens: 128, HiddenDim: 256,
			GateCols: 128, UpCols: 128, QKVCols: 256, WeightFormat: "nvfp4",
		})
		if err != nil {
			t.Fatal(err)
		}
		n, bad := tmemaddr.CheckPTX(plan.PTXPreview())
		if n == 0 {
			t.Fatal("PTX has no tcgen05.ld or tcgen05.st")
		}
		for _, s := range bad {
			t.Errorf("lane-dependent tensor memory address: %v", s)
		}
	})
}

// A tmemSource is CUDA C++ source from a generator that issues tcgen05.ld
// or tcgen05.st.
type tmemSource struct {
	name string
	src  func() (string, error)
}

func tmemSources() []tmemSource {
	ep := func(args ...string) (string, error) { return args[0], nil }
	params := []string{"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b", "float* __restrict__ out"}
	return []tmemSource{
		{"sparse", TCGen05SparseGEMM{Name: "sparse", M: 128, N: 128, K: 64, Target: "sm_100a", CTAGroup: 1, BlockScaledNVFP4: true}.CUDAFile},
		{"rubin lut", TCGen05LUTDecompressGEMM{Name: "lut", M: 128, N: 128, K: 64, Target: "sm_107f", CollectorA: CollectorUse, CollectorB: CollectorFill}.CUDAFile},
		{"rubin early release", TCGen05EarlyReleasePipelineGEMM{Name: "er", M: 128, N: 128, K: 128, Stages: 2, ClusterCTAs: 16, Target: "sm_107f"}.CUDAFile},
		{"mxfp8", TCGen05MXFP8GEMM{Name: "mxfp8", M: 128, N: 128, K: 64}.CUDAFile},
		{"weights stationary", TCGen05WeightsStationaryGEMM{M: 128, N: 128, K: 64, Target: "sm_107a"}.CUDAFile},
		{"kv subspace", TCGen05KVSubspaceProject{Name: "kvp", Dim: 64, Rank: 32, Target: "sm_100a"}.CUDAFile},
		{"cluster2", withPrelude(TCGen05Cluster2GEMM{Name: "c2", M: 256, N: 128, K: 32}.CUDA)},
		{"block scaled", withPrelude(TCGen05BlockScaledGEMM{Name: "bs", M: 128, N: 128, K: 64}.CUDA)},
		{"tmem flash attention", withPrelude(TCGen05TMEMFlashAttention{Name: "fa", M: 128, KV: 64, D: 64}.CUDA)},
		{"paged attention", func() (string, error) {
			return TCGen05PagedAttention{Name: "pa", NumQHeads: 4, NumKVHeads: 2, HeadDim: 16, PageSize: 8, MaxPages: 4, SeqLen: 12, Target: "sm_100a", CTAGroup: 1, PingPong: true}.Source(), nil
		}},
		{"paged attention sm_103a", func() (string, error) {
			return TCGen05PagedAttention{Name: "pa", NumQHeads: 4, NumKVHeads: 2, HeadDim: 16, PageSize: 8, MaxPages: 4, SeqLen: 12, Target: "sm_103a", CTAGroup: 1, PingPong: true}.Source(), nil
		}},
		{"mla paged attention", func() (string, error) {
			return TCGen05MLAPagedAttention{Name: "mla", NumHeads: 4, KVLoRARank: 16, RoPEDim: 8, PageSize: 16, SeqLen: 32, Target: "sm_100a", CTAGroup: 1, PingPong: true}.Source(), nil
		}},
		{"flash logits", FlashLogitsSchedule{Name: "fl", Target: "sm_100a", TileV: 64, VocabSize: 256, HiddenDim: 64, Temperature: 1, DoubleBuffer: true}.CUDAFile},
		{"dynsparse", TCGen05DynSparseSwiGLU{Name: "dyn", Target: "sm_100a"}.CUDAFile},
		{"tma multicast", TCGen05TMAMulticastGatherGEMM{Name: "tma", Target: "sm_100a"}.CUDAFile},
		{"ld red", TCGen05LdRed{M: 128, N: 128, RedOp: LdRedMax, Abs: true, Target: "sm_103a"}.CUDAFile},
		{"ld spcompress", TCGen05LdSpCompress{M: 128, N: 128, RedOp: LdRedMax, Abs: true, Target: "sm_107a"}.CUDAFile},
		{"ld red spcompress", TCGen05LdSpCompress{M: 128, N: 128, RedOp: LdRedMax, Abs: true, WithReduction: true, Target: "sm_107a"}.CUDAFile},
		{"gemm", TCGen05GEMM{Name: "gemm", N: 128, K: 64, Weight: WeightBF16}.Source},
		{"gemm glu", TCGen05GEMM{Name: "glu", N: 128, K: 64, Weight: WeightBF16, Epilogue: TileGLU}.Source},
		{"lora", SegmentedLoRASchedule{Name: "lora", DimIn: 64, DimOut: 256, TileN: 256, BK: 32, MaxRank: 64}.CUDAFile},
		{"ssm", SSMChunkSchedule{Name: "ssm", HeadDimK: 64, HeadDimV: 64, ChunkLen: 64, NumChunks: 4, ConvKernel: 4}.CUDAFile},
		{"ttt", TTTSchedule{Name: "ttt", HeadDim: 64, ChunkLen: 64, NumChunks: 3, LR: 0.003, WeightDecay: 0.01, Momentum: 0.5}.CUDAFile},
		{"tubelet", TubeletPatchSpec{Name: "tubelet", Frames: 3, Height: 9, Width: 10, Channels: 4, PatchT: 2, PatchH: 4, PatchW: 4, EmbedDim: 256}.CUDA},
		{"jagged attention", JaggedAttention{Name: "jagged", MRoPE: MRoPESpec{HeadDim: 32, PairsT: 4, PairsH: 6, PairsW: 6, BaseTheta: 1e4}}.CUDA},
		{"block fp8", BlockFP8GEMM{Name: "bfp8", N: 128, K: 256}.CUDA},
		{"umma bf16", CUDALowerUMMAGEMMOpts{Name: "k", N: 256, K: 192, Weight: clWeightBF16, Out: clF32, EpilogueCUDA: ep, BN: 128, Stages: 2, Params: params}.CUDA},
		{"umma nvfp4", CUDALowerUMMAGEMMOpts{Name: "k", N: 128, K: 768, Weight: clWeightNVFP4, Out: clF32, EpilogueCUDA: ep, BN: 128, Stages: 2, Params: params}.CUDA},
	}
}

// TestTMEMConvergence checks that every warp-collective tcgen05
// instruction the generators here emit, and every call of a helper issuing
// one, runs under conditions that hold for whole warps: .sync.aligned
// requires every thread of the warp to execute it. TCGen05LdRed's,
// TCGen05LdSpCompress's and SSMChunkSchedule's loads and stores used to
// run under per-thread conditions such as row < M and tid < L, and fail
// this test.
func TestTMEMConvergence(t *testing.T) {
	for _, tt := range tmemSources() {
		t.Run(tt.name, func(t *testing.T) {
			src, err := tt.src()
			if err != nil {
				t.Fatal(err)
			}
			n, bad, err := tmemaddr.CheckCUDAConvergence(src)
			if err != nil {
				t.Fatal(err)
			}
			if n == 0 {
				t.Fatal("source has no warp-collective tcgen05 instruction")
			}
			for _, s := range bad {
				t.Errorf("lane-dependent condition: %v", s)
			}
		})
	}
}

// TestTMEMConvergenceMutation checks that TestTMEMConvergence would see a
// lane-dependent continue that skips a load: TCGen05LdRed's NaN path
// continues after the iteration's eg_tcgen05_ld_row, which every lane
// reaches, and is not reported; moving a NaN test before the load is.
func TestTMEMConvergenceMutation(t *testing.T) {
	src, err := TCGen05LdRed{M: 128, N: 128, RedOp: LdRedMax, Abs: true, NaN: true, Target: "sm_103a"}.CUDAFile()
	if err != nil {
		t.Fatal(err)
	}
	const load = "            const float raw = eg_tcgen05_ld_row(tmem, warp, base_taddr + (uint32_t)col);\n"
	if strings.Count(src, load) != 1 {
		t.Fatalf("source has %d copies of the load %q, want 1", strings.Count(src, load), load)
	}
	tests := []struct {
		name string
		src  string
		bad  bool
	}{
		{"as emitted", src, false},
		{"continue before the load", strings.Replace(src, load, "            if (isnan(in_tmem[row * N + col])) continue;\n"+load, 1), true},
		{"break after the load", strings.Replace(src, load, load+"            if (isnan(raw)) break;\n", 1), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, bad, err := tmemaddr.CheckCUDAConvergence(tt.src)
			if err != nil {
				t.Fatal(err)
			}
			if got := len(bad) > 0; got != tt.bad {
				t.Errorf("lane-dependent condition reported = %v, want %v (%v)", got, tt.bad, bad)
			}
		})
	}
}
