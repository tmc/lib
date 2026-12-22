package budget

import (
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strconv"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	fabric_nvl72 "github.com/tmc/lib/nvidia/x/fabric/nvl72"
	model "github.com/tmc/lib/nvidia/x/ir/plan"
	mxfp4 "github.com/tmc/lib/nvidia/x/nn/quant"
	cuptix_dutycycle "github.com/tmc/lib/nvidia/x/obs/cuptix/dutycycle"
	tile_tcgen05 "github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// The other lane: tcgen05, nvl72, and the rest of nvidia/ outside the
// llama-infer, cudalower, egraph and cuda lanes.

func otherUnits() []unit {
	return slices.Concat(tcgen05Units(), blockScaledUMMAUnits(), []unit{mmaarithProbeUnit()}, nvl72Units(), miscUnits(), []unit{fp4PagedUnit()}, paralleldraftUnits())
}

var otherSites = func() map[string]site {
	m := make(map[string]site)
	for _, s := range []map[string]site{tcgen05Sites, mmaarithSites, nvl72Sites, miscSites, errboundSites()} {
		maps.Copy(m, s)
	}
	return m
}()

func blockScaledUMMAUnits() []unit {
	f8 := tile_tcgen05.BlockFP8GEMM{Name: "w20_block_fp8", N: 192, K: 384}
	f8mm := tile_tcgen05.BlockFP8GEMM{Name: "w22_block_fp8_multimem", N: 192, K: 384, Multimem: true}
	f4 := tile_tcgen05.BlockNVFP4GEMM{Name: "umma_nvfp4_exact_prefill", N: 128, K: 768}
	f4mm := tile_tcgen05.BlockNVFP4GEMM{Name: "w22_nvfp4_ue4m3_multimem", N: 128, K: 768, Multimem: true}
	f4e8 := tile_tcgen05.BlockNVFP4GEMM{Name: "umma_nvfp4_e8m0_prefill", N: 128, K: 768, UE8M0: true}
	f4e8mm := tile_tcgen05.BlockNVFP4GEMM{Name: "w22_nvfp4_ue8m0_multimem", N: 128, K: 768, UE8M0: true, Multimem: true}
	source := func(cuda func() (string, error)) func() (string, error) {
		return func() (string, error) {
			s, err := cuda()
			if err != nil {
				return "", err
			}
			return nvrtc.Prelude + s, nil
		}
	}
	return []unit{
		{
			name: "tcgen05/umma-block-fp8", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f8.CUDA),
			kernels: []kernel{{entry: f8.Name, block: 128, smem: f8.SharedBytes(), declared: f8.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/blockfp8_test.go TestBlockFP8LagLane"}},
		},
		{
			name: "tcgen05/umma-block-fp8-multimem", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f8mm.CUDA),
			kernels: []kernel{{entry: f8mm.Name, block: 128, smem: f8mm.SharedBytes(), declared: f8mm.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/tp_ep_multimem_test.go TestBlockFP8MultimemMultiRankLagLane"}},
		},
		{
			name: "tcgen05/umma-block-nvfp4", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f4.CUDA),
			kernels: []kernel{{entry: "_Z24umma_nvfp4_exact_prefilli14CUtensorMap_stS_S_S_PKfPf", block: 128, smem: f4.SharedBytes(), declared: f4.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/umma_nvfp4_test.go TestUMMANVFP4LagLane"}},
		},
		{
			name: "tcgen05/umma-block-nvfp4-multimem", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f4mm.CUDA),
			kernels: []kernel{{entry: "_Z24w22_nvfp4_ue4m3_multimemi14CUtensorMap_stS_S_S_PKfPf", block: 128, smem: f4mm.SharedBytes(), declared: f4mm.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/tp_ep_multimem_test.go TestBlockNVFP4MultimemMultiRankLagLane"}},
		},
		{
			name: "tcgen05/umma-block-nvfp4-ue8m0", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f4e8.CUDA),
			kernels: []kernel{{entry: "_Z23umma_nvfp4_e8m0_prefilli14CUtensorMap_stS_S_S_PKfPf", block: 128, smem: f4e8.SharedBytes(), declared: f4e8.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/umma_nvfp4_test.go TestUMMANVFP4LagLane"}},
		},
		{
			name: "tcgen05/umma-block-nvfp4-ue8m0-multimem", archs: []string{sm100a}, flags: tcgen05Flags,
			source: source(f4e8mm.CUDA),
			kernels: []kernel{{entry: "_Z24w22_nvfp4_ue8m0_multimemi14CUtensorMap_stS_S_S_PKfPf", block: 128, smem: f4e8mm.SharedBytes(), declared: f4e8mm.SharedBytes(),
				launcher: "nvidia/x/tile/tcgen05/tp_ep_multimem_test.go TestBlockNVFP4MultimemMultiRankLagLane"}},
		},
	}
}

// The tcgen05 emitters write CUDA C++ for callers to compile; the package
// compiles nothing itself. Shipping callers are the e-graph lowerings
// (egraph/model/arch_sm100.go, egraph/model/lower_all.go) and
// cmd/nvl72doctor, which compiles with nvcc -std=c++17. The lowerings size
// kernels from the model; the configurations below use Llama-3.1-8B
// (hidden 4096, 32 query heads) with NVFP4
// weights and a 64-token decode window. Emitters with no caller outside
// tests use the configuration their native test (tcgen05/*_test.go)
// builds, as cited per unit.
//
// The emitters bake Target into the source, so each unit is one target,
// except scale_vec_4x, whose source has none.

// tcgen05Llama8B is Llama-3.1-8B with NVFP4 weights and FP8 KV, as
// model.CompileProductionModel lowers it.
var tcgen05Llama8B = model.ArchConfig{
	HiddenSize: 4096, IntermediateSize: 14336, NumHiddenLayers: 32, NumAttentionHeads: 32, NumKeyValueHeads: 8, HeadDim: 128,
	RMSNormEps: 1e-5, WeightDType: cuda.E2M1, KVDType: cuda.E4M3,
}

const (
	tcgen05Hidden = 4096
	tcgen05QHeads = 32
	tcgen05SeqLen = 64
)

// tcgen05KDim is the K that egraph/model/lower_all.go
// emitSpecializedKernelsForTarget gives the sm_100a/sm_103a GEMMs:
// clampMultipleOf16(hidden, 64, 256) rounded down to 64.
const tcgen05KDim = 256

var tcgen05Flags = []string{"-std=c++17"}

// tcgen05Threads returns the threads in block.
func tcgen05Threads(block [3]int) int { return block[0] * block[1] * block[2] }

// tcgen05GridThreads returns the threads per block of a Grid method.
func tcgen05GridThreads(_, block [3]int) int { return tcgen05Threads(block) }

// prelude returns a source that is tcgen05.Prelude followed by f's text,
// as the CUDAFile methods and the native tests build a translation unit.
func tcgen05WithPrelude(f func() (string, error)) func() (string, error) {
	return func() (string, error) {
		s, err := f()
		if err != nil {
			return "", err
		}
		return tile_tcgen05.Prelude + "\n" + s, nil
	}
}

// tcgen05WithLauncher returns a source that is tcgen05.Prelude, the kernel
// cuda returns and the host launcher launcher returns.
func tcgen05WithLauncher(cuda, launcher func() (string, error)) func() (string, error) {
	return func() (string, error) {
		s, err := cuda()
		if err != nil {
			return "", err
		}
		l, err := launcher()
		if err != nil {
			return "", err
		}
		return tile_tcgen05.Prelude + "\n" + s + "\n" + l, nil
	}
}

var tcgen05LauncherSmemRE = regexp.MustCompile(`constexpr int smem = (\d+);`)

// launcherSmem returns the dynamic shared memory the emitted host launcher
// passes, or -1 if it names none.
func tcgen05LauncherSmem(launcher func() (string, error)) int {
	s, err := launcher()
	if err != nil {
		return -1
	}
	m := tcgen05LauncherSmemRE.FindStringSubmatch(s)
	if m == nil {
		return -1
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

func tcgen05Units() []unit {
	// egraph/model/arch_sm100.go EmitSM100TCGen05Suite: g1.
	gemm := tile_tcgen05.TCGen05GEMM{
		Name: "llama_tcgen05_gemm", N: tcgen05Hidden, K: tcgen05Hidden,
		BM: 128, BN: 128, BK: 64,
		Weight: tile_tcgen05.WeightNVFP4, Out: cuda.BF16, Epilogue: tile_tcgen05.TileLinear,
	}
	_, gemmBlock := gemm.Grid(1)

	// egraph/model/arch_sm100.go EmitSM100TCGen05Suite: c2, with K
	// clampMultipleOf16(hidden, 16, 64).
	c2 := tile_tcgen05.TCGen05Cluster2GEMM{Name: "llama_tcgen05_cluster2_gemm", M: 256, N: 128, K: 64}
	// egraph/model/lower_all.go emitSpecializedKernelsForTarget, sm_100a.
	bs := tile_tcgen05.TCGen05BlockScaledGEMM{Name: "sm100_tcgen05_block_scaled_gemm", M: 128, N: 128, K: tcgen05KDim}
	// egraph/model/arch_sm100.go EmitSM100TCGen05Suite: fa.
	fa := tile_tcgen05.TCGen05TMEMFlashAttention{Name: "llama_tcgen05_tmem_flash_attn", M: 128, KV: 64, D: 64}

	// egraph/model/arch_sm100.go EmitLayerCLCKernels, the default
	// projection kernel.
	clc := tile_tcgen05.CLCPersistentTileGEMM{
		Name: "llama_clc_tile_gemm", N: tcgen05Hidden, K: tcgen05Hidden,
		BM: 64, BN: 64, BK: 64, ActiveCTAs: 4,
		Weight: tile_tcgen05.WeightNVFP4, Out: cuda.BF16,
	}

	// egraph/model/lower_all.go emitSpecializedKernelsForTarget builds
	// the paged attention from the model (Llama-3.1-8B: 32 Q heads, 8 KV
	// heads, head dim 128, page 16, NVFP4 KV). Two ping-pong stages of
	// fp32 K and V for 8 KV heads need 256 KiB, above the 227 KiB opt-in
	// limit, so the lowering takes one stage. The units compile what
	// CompileProductionModel emits, which must be this configuration.
	paged := func(name, target string) tile_tcgen05.TCGen05PagedAttention {
		return tile_tcgen05.TCGen05PagedAttention{
			Name: name, NumQHeads: tcgen05QHeads, NumKVHeads: 8, HeadDim: 128,
			PageSize: 16, SeqLen: tcgen05SeqLen, Target: target, CTAGroup: 1,
			KVFormat: tile_tcgen05.WeightNVFP4,
		}
	}
	shipped := func(pa tile_tcgen05.TCGen05PagedAttention) func() (string, error) {
		return func() (string, error) {
			plan, err := model.CompileProductionModel(tcgen05Llama8B, model.ProductionCompileOptions{Target: pa.Target})
			if err != nil {
				return "", err
			}
			src := plan.SpecializedKernels["attention"]
			if src != pa.Source() {
				return "", fmt.Errorf("%s: CompileProductionModel emits another paged attention than the unit names", pa.Target)
			}
			return src, nil
		}
	}
	// egraph/model/lower_all.go emitSpecializedKernelsForTarget.
	mla := func(name, target string) tile_tcgen05.TCGen05MLAPagedAttention {
		return tile_tcgen05.TCGen05MLAPagedAttention{
			Name: name, NumHeads: tcgen05QHeads, KVLoRARank: 16, RoPEDim: 8,
			PageSize: 16, SeqLen: tcgen05SeqLen, Target: target, CTAGroup: 1, PingPong: true,
		}
	}
	pa100, pa103 := paged("sm100_tcgen05_paged_attention", sm100a), paged("sm103_tcgen05_paged_attention", sm103a)
	mla100, mla103 := mla("sm100_tcgen05_mla_paged_attention", sm100a), mla("sm103_tcgen05_mla_paged_attention", sm103a)

	// egraph/model/lower_all.go emitSpecializedKernelsForTarget,
	// AllowSparse2to4.
	sparse := func(name, target string, k int) tile_tcgen05.TCGen05SparseGEMM {
		return tile_tcgen05.TCGen05SparseGEMM{Name: name, M: 128, N: 128, K: k, Target: target, CTAGroup: 1, BlockScaledNVFP4: true}
	}
	sp100, sp103 := sparse("sm100_tcgen05_sparse_gemm", sm100a, tcgen05KDim), sparse("sm103_tcgen05_sparse_gemm", sm103a, 128)

	// cmd/nvl72doctor/compile.go kernels compiles the zero value for
	// sm_100* and sm_103*; egraph/model/lower_all.go builds M=N=K=128,
	// which are its defaults.
	sv4 := tile_tcgen05.TCGen05ScaleVec4XGEMM{}

	// egraph/model/lower_all.go emitSpecializedKernelsForTarget, sm_103a.
	ldRed := tile_tcgen05.TCGen05LdRed{M: 128, N: 128, RedOp: tile_tcgen05.LdRedMax, Abs: true, Target: sm103a}

	// No caller outside tests: tcgen05/native_decode_test.go
	// buildTCGen05DecodeFixtures.
	dyn := tile_tcgen05.TCGen05DynSparseSwiGLU{Name: "decode_dynsparse_swiglu", Target: sm100a}
	flash := tile_tcgen05.FlashLogitsSchedule{Name: "decode_flash_logits", Target: sm100a, TileV: 64, VocabSize: 256, HiddenDim: 64, Temperature: 1, DoubleBuffer: true}
	kvp := tile_tcgen05.TCGen05KVSubspaceProject{Name: "decode_kv_subspace_project", Dim: 64, Rank: 32, Target: sm100a}

	// No caller outside tests: tcgen05/recurrent_native_test.go
	// tmNativeCases.
	lora := tile_tcgen05.SegmentedLoRASchedule{Name: "lora_native", Target: sm100a, DimIn: 64, DimOut: 128, TileN: 64, BK: 32, MaxRank: 64}
	ssm := tile_tcgen05.SSMChunkSchedule{Name: "ssm_native", Target: sm100a, Variant: tile_tcgen05.SSMGatedDeltaNet, HeadDimK: 32, HeadDimV: 32, ChunkLen: 32, NumChunks: 4, ConvKernel: 4}
	ttt := tile_tcgen05.TTTSchedule{Name: "ttt_native", Target: sm100a, Variant: tile_tcgen05.TTTTitansMomentum, HeadDim: 32, ChunkLen: 32, NumChunks: 3, LR: 0.003, WeightDecay: 0.01, Momentum: 0.5}
	tube := tile_tcgen05.TubeletPatchSpec{Name: "tubelet_native", Target: sm100a, Frames: 3, Height: 9, Width: 10, Channels: 4, PatchT: 2, PatchH: 4, PatchW: 4, EmbedDim: 256}
	jag := tile_tcgen05.JaggedAttention{Name: "jagged_native", Target: sm100a, Causal: true, MRoPE: tile_tcgen05.MRoPESpec{HeadDim: 32, PairsT: 4, PairsH: 6, PairsW: 6, BaseTheta: 1e4}}

	// No caller outside tests: tcgen05/mxfp8_fp6_test.go.
	mx := tile_tcgen05.TCGen05MXFP8GEMM{Name: "tcgen05_mxfp8_gemm", M: 128, N: 128, K: 64}
	// No caller outside tests: tcgen05/cluster2_native_test.go
	// cluster2Kernels.
	tma := tile_tcgen05.TCGen05TMAMulticastGatherGEMM{Name: "tma_multicast_gather_gemm", Target: sm100a}

	const (
		harness   = "nvidia/x/tile/tcgen05/native_test.go buildTCGen05DeviceHarness"
		wave1213  = "nvidia/x/tile/tcgen05/native_test.go buildTCGen05Wave12And13Fixtures"
		decode    = "nvidia/x/tile/tcgen05/native_decode_test.go buildTCGen05DecodeFixtures"
		recurrent = "nvidia/x/tile/tcgen05/recurrent_native_test.go buildTMNativeHarness"
		cluster2  = "nvidia/x/tile/tcgen05/cluster2_native_test.go TestTCGen05Cluster2NativeCompile"
	)

	return []unit{
		{
			name:    "tcgen05/gemm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  gemm.Source,
			kernels: []kernel{{entry: "_Z18llama_tcgen05_gemmiPKhS0_S0_S0_Pt", block: tcgen05Threads(gemmBlock), smem: tcgen05LauncherSmem(gemm.Launcher), declared: gemm.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/tcgen05.go TCGen05GEMM.Launcher"}},
		},
		{
			name:    "tcgen05/cluster2_gemm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithLauncher(c2.CUDA, c2.Launcher),
			kernels: []kernel{{entry: "_Z27llama_tcgen05_cluster2_gemmPKfS0_Pf", block: tcgen05GridThreads(c2.Grid()), smem: tcgen05LauncherSmem(c2.Launcher), declared: c2.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/tcgen05_advanced.go TCGen05Cluster2GEMM.Launcher"}},
		},
		{
			name:    "tcgen05/block_scaled_gemm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithPrelude(bs.CUDA),
			kernels: []kernel{{entry: "_Z31sm100_tcgen05_block_scaled_gemmPKhS0_S0_S0_Pf", block: tcgen05GridThreads(bs.Grid()), launcher: harness}},
		},
		{
			name:    "tcgen05/tmem_flash_attention",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithLauncher(fa.CUDA, fa.Launcher),
			kernels: []kernel{{entry: "_Z29llama_tcgen05_tmem_flash_attnPKfS0_S0_Pf", block: tcgen05GridThreads(fa.Grid()), smem: tcgen05LauncherSmem(fa.Launcher), declared: fa.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/tcgen05_advanced.go TCGen05TMEMFlashAttention.Launcher"}},
		},
		{
			name:       "tcgen05/clc_tile_gemm",
			archs:      []string{sm100a},
			flags:      tcgen05Flags,
			source:     clc.Source,
			kernels:    []kernel{{entry: "_Z19llama_clc_tile_gemmiPKtPKhS2_PKfPt", block: 128, launcher: "nvidia/x/tile/tcgen05/clc.go CLCPersistentTileGEMM.Launcher"}},
			exceptions: map[string]exception{"sm_100a _Z19llama_clc_tile_gemmiPKtPKhS2_PKfPt": {frame: 1024, why: "known, not fixed in this lane"}},
		},
		{
			name:    "tcgen05/paged_attention_sm100",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  shipped(pa100),
			kernels: []kernel{{entry: "_Z29sm100_tcgen05_paged_attentionPKfS0_S0_PKiPf", block: tcgen05Threads(pa100.Block()), smem: tcgen05LauncherSmem(text(pa100.Launcher())), declared: pa100.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/attention.go TCGen05PagedAttention.Launcher"}},
		},
		{
			name:    "tcgen05/paged_attention_sm103",
			archs:   []string{sm103a},
			flags:   tcgen05Flags,
			source:  shipped(pa103),
			kernels: []kernel{{entry: "_Z29sm103_tcgen05_paged_attentionPKfS0_S0_PKiPf", block: tcgen05Threads(pa103.Block()), smem: tcgen05LauncherSmem(text(pa103.Launcher())), declared: pa103.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/attention.go TCGen05PagedAttention.Launcher"}},
		},
		{
			name:    "tcgen05/mla_paged_attention_sm100",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  text(mla100.Source()),
			kernels: []kernel{{entry: "_Z33sm100_tcgen05_mla_paged_attentionPKfS0_S0_S0_PKiPf", block: tcgen05Threads(mla100.Block()), launcher: "nvidia/x/tile/tcgen05/attention.go TCGen05MLAPagedAttention.Launcher"}},
		},
		{
			name:    "tcgen05/mla_paged_attention_sm103",
			archs:   []string{sm103a},
			flags:   tcgen05Flags,
			source:  text(mla103.Source()),
			kernels: []kernel{{entry: "_Z33sm103_tcgen05_mla_paged_attentionPKfS0_S0_S0_PKiPf", block: tcgen05Threads(mla103.Block()), launcher: "nvidia/x/tile/tcgen05/attention.go TCGen05MLAPagedAttention.Launcher"}},
		},
		{
			name:    "tcgen05/sparse_gemm_sm100",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithLauncher(sp100.CUDA, sp100.Launcher),
			kernels: []kernel{{entry: "_Z25sm100_tcgen05_sparse_gemmPKfPKjS0_Pf", block: tcgen05GridThreads(sp100.Grid()), smem: tcgen05LauncherSmem(sp100.Launcher), declared: sp100.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/sparse.go TCGen05SparseGEMM.Launcher"}},
		},
		{
			name:    "tcgen05/sparse_gemm_sm103",
			archs:   []string{sm103a},
			flags:   tcgen05Flags,
			source:  tcgen05WithLauncher(sp103.CUDA, sp103.Launcher),
			kernels: []kernel{{entry: "_Z25sm103_tcgen05_sparse_gemmPKfPKjS0_Pf", block: tcgen05GridThreads(sp103.Grid()), smem: tcgen05LauncherSmem(sp103.Launcher), declared: sp103.SharedBytes(), launcher: "nvidia/x/tile/tcgen05/sparse.go TCGen05SparseGEMM.Launcher"}},
		},
		{
			name:    "tcgen05/scale_vec_4x",
			archs:   []string{sm100a, sm103a},
			flags:   tcgen05Flags,
			source:  sv4.CUDAFile,
			kernels: []kernel{{entry: "_Z25tcgen05_scale_vec_4x_gemmPKhS0_S0_S0_Pf", block: tcgen05GridThreads(sv4.Grid()), launcher: harness}},
		},
		{
			name:    "tcgen05/ld_red",
			archs:   []string{sm103a},
			flags:   tcgen05Flags,
			source:  ldRed.CUDAFile,
			kernels: []kernel{{entry: "_Z21eg_tcgen05_ld_red_f32PKfPfS1_ii", block: tcgen05GridThreads(ldRed.Grid()), launcher: wave1213}},
		},
		{
			name:    "tcgen05/dynsparse_swiglu",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  dyn.CUDAFile,
			kernels: []kernel{{entry: "_Z23decode_dynsparse_swigluPKfS0_S0_PfPjS1_S1_", block: tcgen05GridThreads(dyn.Grid()), launcher: decode}},
		},
		{
			name:    "tcgen05/flash_logits",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  flash.CUDAFile,
			kernels: []kernel{{entry: "_Z19decode_flash_logitsPKfS0_PKiPiPfS4_S4_", block: 128, launcher: decode}},
		},
		{
			name:    "tcgen05/kv_subspace_project",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  kvp.CUDAFile,
			kernels: []kernel{{entry: "_Z26decode_kv_subspace_projectPKfS0_Pf", block: tcgen05GridThreads(kvp.Grid()), launcher: decode}},
		},
		{
			name:    "tcgen05/lora",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  lora.CUDAFile,
			kernels: []kernel{{entry: "_Z11lora_nativeiiPKiS0_S0_S0_S0_S0_PKfS2_S2_S2_S2_Pf", block: tcgen05GridThreads(lora.Grid(64)), smem: lora.SharedBytes(), declared: lora.SharedBytes(), launcher: recurrent}},
		},
		{
			name:    "tcgen05/ssm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  ssm.CUDAFile,
			kernels: []kernel{{entry: "_Z10ssm_nativeiPKfS0_S0_S0_S0_S0_S0_S0_PfS1_", block: tcgen05GridThreads(ssm.Grid(2, 1)), smem: ssm.SharedBytes(), declared: ssm.SharedBytes(), launcher: recurrent}},
		},
		{
			name:    "tcgen05/ttt",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  ttt.CUDAFile,
			kernels: []kernel{{entry: "_Z10ttt_nativeiPKfS0_S0_S0_PfS1_S1_", block: tcgen05GridThreads(ttt.Grid(2, 1)), smem: ttt.SharedBytes(), declared: ttt.SharedBytes(), launcher: recurrent}},
		},
		{
			name:    "tcgen05/tubelet_patch",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithPrelude(tube.CUDA),
			kernels: []kernel{{entry: "_Z14tubelet_nativePKfS0_Pf", block: tcgen05GridThreads(tube.Grid()), smem: tube.SharedBytes(), declared: tube.SharedBytes(), launcher: recurrent}},
		},
		{
			name:    "tcgen05/jagged_attention",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tcgen05WithPrelude(jag.CUDA),
			kernels: []kernel{{entry: "_Z13jagged_nativeiPKiS0_S0_PKfS0_S2_S2_S2_Pf", block: 128, smem: jag.SharedBytes(), declared: jag.SharedBytes(), launcher: recurrent}},
		},
		{
			name:    "tcgen05/mxfp8_gemm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  mx.CUDAFile,
			kernels: []kernel{{entry: "_Z18tcgen05_mxfp8_gemmPKhS0_S0_S0_Pf", block: tcgen05GridThreads(mx.Grid()), launcher: "nvidia/x/tile/tcgen05/mxfp8_fp6_test.go TestTCGen05MXFP8AndW4A8GEMM"}},
		},
		{
			name:    "tcgen05/tma_multicast_gather_gemm",
			archs:   []string{sm100a},
			flags:   tcgen05Flags,
			source:  tma.CUDAFile,
			kernels: []kernel{{entry: "_Z25tma_multicast_gather_gemmPKfPKiS0_Pf", block: tcgen05GridThreads(tma.Grid()), launcher: cluster2}},
		},
	}
}

var tcgen05Sites = map[string]site{
	"nvidia/x/tile/tcgen05/blockfp8.go":          {n: 1, units: []string{"tcgen05/umma-block-fp8", "tcgen05/umma-block-fp8-multimem"}},
	"nvidia/x/tile/tcgen05/attention.go":         {n: 2, units: []string{"tcgen05/paged_attention_sm100", "tcgen05/paged_attention_sm103", "tcgen05/mla_paged_attention_sm100", "tcgen05/mla_paged_attention_sm103"}},
	"nvidia/x/tile/tcgen05/clc.go":               {n: 1, units: []string{"tcgen05/clc_tile_gemm"}},
	"nvidia/x/tile/tcgen05/dynsparse.go":         {n: 1, units: []string{"tcgen05/dynsparse_swiglu"}},
	"nvidia/x/tile/tcgen05/flash_logits.go":      {n: 1, units: []string{"tcgen05/flash_logits"}},
	"nvidia/x/tile/tcgen05/kv_subspace.go":       {n: 1, units: []string{"tcgen05/kv_subspace_project"}},
	"nvidia/x/tile/tcgen05/ld_red_spcompress.go": {n: 2, units: []string{"tcgen05/ld_red"}}, // TCGen05LdSpCompress is sm_107a only; see rubin.go
	"nvidia/x/tile/tcgen05/lora.go":              {n: 1, units: []string{"tcgen05/lora"}},
	"nvidia/x/tile/tcgen05/multimodal.go":        {n: 2, units: []string{"tcgen05/tubelet_patch", "tcgen05/jagged_attention"}},
	"nvidia/x/tile/tcgen05/mxfp8_fp6.go":         {n: 1, units: []string{"tcgen05/mxfp8_gemm"}},
	"nvidia/x/tile/tcgen05/rubin.go":             {n: 2, gap: "only built for sm_107a/sm_107f (Vera Rubin) by egraph/model/lower_all.go and the tcgen05 native tests; allArchs has no sm_107 target for the budget check. Revisit when it gains one."},
	"nvidia/x/tile/tcgen05/sparse.go":            {n: 1, units: []string{"tcgen05/sparse_gemm_sm100", "tcgen05/sparse_gemm_sm103"}},
	"nvidia/x/tile/tcgen05/spcompress.go":        {n: 1, skip: "test-only: sm_107a/sm_107f only (Vera Rubin), built only by tcgen05/native_test.go; allArchs has no sm_107 target for the budget check"},
	"nvidia/x/tile/tcgen05/ssm.go":               {n: 1, units: []string{"tcgen05/ssm"}},
	"nvidia/x/tile/tcgen05/tcgen05.go":           {n: 1, units: []string{"tcgen05/gemm"}},
	"nvidia/x/tile/tcgen05/tcgen05_advanced.go":  {n: 3, units: []string{"tcgen05/cluster2_gemm", "tcgen05/block_scaled_gemm", "tcgen05/tmem_flash_attention", "tcgen05/scale_vec_4x"}},
	"nvidia/x/tile/tcgen05/tma_multicast.go":     {n: 1, units: []string{"tcgen05/tma_multicast_gather_gemm"}},
	"nvidia/x/tile/tcgen05/ttt.go":               {n: 1, units: []string{"tcgen05/ttt"}},
	"nvidia/x/tile/tcgen05/ws_exclusive.go":      {n: 1, skip: "test-only: no caller outside tests; tcgen05/native_test.go builds it only for sm_107a (Vera Rubin); allArchs has no sm_107 target for the budget check"},
}

// The nvl72 emitters build whole translation units (preludes, kernels and
// host launchers) that their callers compile with nvcc -std=c++17
// (cmd/nvl72doctor compileOne, the nvl72 native tests). Multimem and
// fabric PTX sits behind __CUDA_ARCH__ guards, so a unit with no target of
// its own ships on allArchs. None of the kernels requests dynamic shared
// memory.

// nvl72Doctor are the collectives cmd/nvl72doctor compiles at 72 ranks
// (nvidia/x/cmd/nvl72doctor/compile.go kernels), for the node's arch and
// the gb200-nvl72 and gb300-nvl72 profiles' (check.go profiles); a GB10
// development box adds sm_121a.
var (
	nvl72DoctorArchs   = []string{sm100a, sm103a, sm121a}
	nvl72DoctorAR      = fabric_nvl72.AllReduceResidualRMSNorm{Name: "doctor_allreduce_rmsnorm", Cols: 8192, Ranks: 72, DType: cuda.BF16}
	nvl72DoctorCombine = fabric_nvl72.NVLinkMoECombine{Name: "doctor_moe_combine", Cols: 8192, TopK: 8, Ranks: 72, DType: cuda.BF16}
)

// nvl72RackEP is a GB300 rack EP megakernel with the C2C model off, so it
// needs no uncited figure; its TotalCTAs is cudadevicetable's GB300 SM
// count. Nothing outside nvl72's tests calls CompileRackEPMegakernel.
var nvl72RackEP = fabric_nvl72.RackEPMegakernelConfig{
	Name:          "gb300_rack_ep",
	Generation:    fabric_nvl72.GenGB300,
	NumRacks:      2,
	TokensPerRank: 64,
	HiddenSize:    4096,
	TopK:          8,
	TotalExperts:  144,
}

func nvl72RackEPPlan() *fabric_nvl72.RackEPMegakernelPlan {
	p, err := fabric_nvl72.CompileRackEPMegakernel(nvl72RackEP)
	if err != nil {
		panic(err)
	}
	return p
}

// nvl72PD is the KV page transfer egraph/model's disaggregated engine
// builds (nvidia/x/egraph/model/pd_engine.go) as egraph/cmd/egserve
// configures it: MLA cache (512 latent + 64 RoPE, page 16 tokens:
// 16*(512+2*64) bytes), Grace C2C staging, a 1024-token prompt (64 pages),
// and two GB300 racks, so the rank count caps at NVL72MaxRanks.
var nvl72PD = fabric_nvl72.NVL72KVPageTransfer{
	Name:               "nvl72_kv_page_transfer",
	NumPages:           64,
	PageBytes:          16 * (512 + 2*64),
	UseMLALatent:       true,
	UseGraceC2CStaging: true,
	NumRanks:           fabric_nvl72.NVL72MaxRanks,
}

// nvl72MultimemRMSNorm is what egraph/model's topology beam search emits
// for RulePullMultimemLdReduce (nvidia/x/egraph/model/dist_autonomous.go
// SearchTopologyAwareBeam): the default hidden size 7168, 128 threads, and
// 72 ranks.
var nvl72MultimemRMSNorm = fabric_nvl72.MultimemRMSNormKernel{Name: "dist_multimem_rmsnorm", Cols: 7168, Ranks: 72, Threads: 128}

// The remaining emitters have no caller outside the nvl72 tests; each
// unit uses its test's configuration.
var (
	nvl72CPRing = fabric_nvl72.ContextParallelRingKernel{
		Name: "cp_ring_striped",
		Schedule: fabric_nvl72.ContextParallelSchedule{Mode: fabric_nvl72.CPStripedRing, SeqLen: 64, TileM: 8, TileN: 8,
			HeadDim: 8, NumQHeads: 4, NumKVHeads: 2, RingDeg: 4}, // context_parallel_test.go TestContextParallelRingKernelHostEmu
	}
	nvl72Router = fabric_nvl72.FusedMoERouter{
		Name:   "native_router",
		Config: fabric_nvl72.MoERouterConfig{NumExperts: 256, NumGroups: 8, TopGroups: 4, TopK: 8, Scoring: fabric_nvl72.RouterSigmoidBiasFree, MTile: 64},
		Tokens: 64,
		Warps:  8, // moe_router_test.go TestFusedMoERouterNative
	}
	nvl72SwitchBwd = fabric_nvl72.SwitchMoEBackwardKernel{
		Name: "moe_bwd_combine",
		Config: fabric_nvl72.MoEBackwardCombineConfig{NumRanks: 4, NumExperts: 12, TopK: 3, HiddenDim: 40,
			HasSharedExp: true, UseSwitchRed: true}, // switch_moe_bwd_test.go TestSwitchMoEBackwardKernelHostEmu
		Tokens: 8,
	}
	// c2c_hybrid_test.go TestC2CDoorbellNative: the default 16x64 task.
	nvl72C2C = fabric_nvl72.C2CDoorbellKernel{Name: "c2c_doorbell", Rounds: 1000, Rows: 16, Cols: 64}
	// example_rack_test.go ExamplePlanMultiRackHierarchicalCollective.
	nvl72MultiRack = fabric_nvl72.MultiRackClusterSpec{
		NumRacks:             8,
		Rack:                 fabric_nvl72.GB300NVL72,
		IntraRackBWGBps:      900.0,
		InterRackRDMA_BWGBps: 100.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  50_000,
	}
)

func nvl72Units() []unit {
	std17 := []string{"-std=c++17"}
	_, arBlock := nvl72DoctorAR.Grid(1)
	_, combineBlock := nvl72DoctorCombine.Grid(1)
	_, cpBlock := nvl72CPRing.Grid()
	_, routerBlock := nvl72Router.Grid()
	_, bwdBlock := nvl72SwitchBwd.Grid()
	_, mmBlock := nvl72MultimemRMSNorm.Grid(1)
	rackEP := nvl72RackEPPlan()
	return []unit{
		{
			name:   "nvl72/allreduce_rmsnorm_72",
			archs:  nvl72DoctorArchs,
			flags:  std17,
			source: nvl72DoctorAR.Source,
			kernels: []kernel{
				{entry: "_Z24doctor_allreduce_rmsnormiPKtS0_S0_PtS1_", block: arBlock[0], launcher: "nvidia/x/fabric/nvl72/collective.go AllReduceResidualRMSNorm.Launcher"},
			},
		},
		{
			name:   "nvl72/moe_combine_72",
			archs:  nvl72DoctorArchs,
			flags:  std17,
			source: nvl72DoctorCombine.Source,
			kernels: []kernel{
				{entry: "_Z18doctor_moe_combineiiPKtPKiPKfPt", block: combineBlock[0], launcher: "nvidia/x/fabric/nvl72/collective.go NVLinkMoECombine.Launcher"},
			},
		},
		{
			name:   "nvl72/context_parallel_ring",
			archs:  allArchs,
			flags:  std17,
			source: nvl72CPRing.Source,
			kernels: []kernel{
				{entry: "_Z15cp_ring_stripedPKfS0_S0_Pf", block: cpBlock[0], launcher: "nvidia/x/fabric/nvl72/context_parallel_test.go TestContextParallelRingKernelHostEmu"},
			},
		},
		{
			name:   "nvl72/multimem_rmsnorm",
			archs:  allArchs,
			flags:  std17,
			source: nvl72MultimemRMSNorm.Source,
			kernels: []kernel{
				{entry: "_Z21dist_multimem_rmsnormiPKtS0_S0_Pf", block: mmBlock[0], launcher: "nvidia/x/fabric/nvl72/dist_egraph_test.go TestMultimemRMSNormKernelNative"},
			},
		},
		{
			name:   "nvl72/rack_ep_megakernel",
			archs:  []string{sm103a}, // GenGB300: plan.TargetArch
			flags:  std17,
			source: text(rackEP.Source),
			kernels: []kernel{
				{entry: "_Z13gb300_rack_epiiiPKfPKiS0_S2_PfS3_S3_S3_S3_P19gb300_rack_ep_state", block: rackEP.ThreadsPerCTA, launcher: "none: nvidia/x/nvl72/ep_megakernel.go CompileRackEPMegakernel emits it, nothing launches it"},
			},
		},
		{
			name:   "nvl72/kv_page_transfer",
			archs:  allArchs,
			flags:  std17,
			source: text(nvl72PD.Source()),
			kernels: []kernel{
				{entry: "_Z22nvl72_kv_page_transferiPKhPKiS2_PhPjS3_", block: nvl72PD.Block()[0], launcher: "nvidia/x/fabric/nvl72/pd_disagg.go NVL72KVPageTransfer.Launcher"},
			},
		},
		{
			name:   "nvl72/moe_router",
			archs:  allArchs,
			flags:  std17,
			source: nvl72Router.Source,
			kernels: []kernel{
				{entry: "_Z13native_routerPKfS0_PiPfS1_S1_S1_S2_S1_", block: routerBlock[0], launcher: "nvidia/x/fabric/nvl72/moe_router.go FusedMoERouter.Launcher"},
			},
			exceptions: map[string]exception{
				sm100a + " _Z13native_routerPKfS0_PiPfS1_S1_S1_S2_S1_": {frame: 32, why: "sm_100a only; known, not fixed in this lane"},
				// The status word and non-finite check (a28de7f99) took
				// sm_121a from 74 registers and no stack to 64 and a spill.
				sm121a + " _Z13native_routerPKfS0_PiPfS1_S1_S1_S2_S1_": {frame: 16, stores: 32, loads: 32, why: "sm_121a only, since the non-finite check; not fixed in this lane"},
			},
		},
		{
			name:   "nvl72/switch_moe_bwd",
			archs:  allArchs,
			flags:  std17,
			source: nvl72SwitchBwd.Source,
			kernels: []kernel{
				{entry: "_Z15moe_bwd_combinePKfS0_S0_S0_PKiPfS3_", block: bwdBlock[0], launcher: "nvidia/x/fabric/nvl72/switch_moe_bwd_test.go TestSwitchMoEBackwardKernelHostEmu"},
			},
		},
		{
			name:   "nvl72/c2c_doorbell",
			archs:  allArchs,
			flags:  std17,
			source: nvl72C2C.Source,
			kernels: []kernel{
				{entry: "_Z12c2c_doorbellPyPKfPfS_S2_Pj", block: 32, launcher: "nvidia/x/fabric/nvl72/c2c_hybrid_test.go TestC2CDoorbellNative"}, // __launch_bounds__(32), c2c_hybrid.go:439
			},
		},
		{
			name:  "nvl72/gin_wide_ep",
			archs: allArchs,
			flags: std17,
			// gin_wide_ep_test.go TestGINHybridWideEPDispatchHostEmu; no caller outside tests.
			source: func() (string, error) { return fabric_nvl72.GINHybridWideEPDispatch(3, 16, 2, 2, 2) },
			kernels: []kernel{
				{entry: "nvl72_gin_hybrid_dispatch", launcher: "nvidia/x/fabric/nvl72/gin_wide_ep_test.go TestGINHybridWideEPDispatchHostEmu"},
			},
		},
		{
			name:  "nvl72/multirack_ibgda",
			archs: allArchs,
			flags: std17,
			source: func() (string, error) {
				p, err := fabric_nvl72.PlanMultiRackHierarchicalCollective(nvl72MultiRack, 64<<20)
				if err != nil {
					return "", err
				}
				return p.IBGDADoorbellCUDA(), nil
			},
			kernels: []kernel{
				{entry: "_Z44eg_multirack_straggler_resilient_moe_combineiijtP21eg_ibgda_wqe_ctrl_segPmPKmmPKfS5_S5_fPfPj", block: 256, launcher: "none: nvidia/x/nvl72/multirack_ibgda.go IBGDADoorbellCUDA emits it, nothing launches it"}, // __launch_bounds__(256), multirack_ibgda.go:312
			},
		},
	}
}

var nvl72Sites = map[string]site{
	"nvidia/x/fabric/nvl72/c2c_hybrid.go":       {n: 1, units: []string{"nvl72/c2c_doorbell"}},
	"nvidia/x/fabric/nvl72/collective.go":       {n: 2, units: []string{"nvl72/allreduce_rmsnorm_72", "nvl72/moe_combine_72"}},
	"nvidia/x/fabric/nvl72/context_parallel.go": {n: 1, units: []string{"nvl72/context_parallel_ring"}},
	"nvidia/x/fabric/nvl72/dist_egraph.go":      {n: 1, units: []string{"nvl72/multimem_rmsnorm"}},
	"nvidia/x/fabric/nvl72/ep_megakernel.go":    {n: 1, units: []string{"nvl72/rack_ep_megakernel"}},
	"nvidia/x/fabric/nvl72/gin_wide_ep.go":      {n: 1, units: []string{"nvl72/gin_wide_ep"}},
	"nvidia/x/fabric/nvl72/moe_router.go":       {n: 1, units: []string{"nvl72/moe_router"}},
	"nvidia/x/fabric/nvl72/multirack_ibgda.go":  {n: 1, units: []string{"nvl72/multirack_ibgda"}},
	"nvidia/x/fabric/nvl72/pd_disagg.go":        {n: 1, units: []string{"nvl72/kv_page_transfer"}},
	"nvidia/x/fabric/nvl72/vera_rubin_nvl72.go": {n: 1, gap: "targets sm_107f only (egraph/model/lower_all.go, RubinTargetArch) and allArchs has no sm_107 target, so Check does not judge it (nvcc 13.5 compiles it: 1 entry, no stack or spill). cudadevicetable has a Rubin sm_107a profile; revisit when allArchs gains an sm_107 target."},
	"nvidia/x/fabric/nvl72/switch_moe_bwd.go":   {n: 1, units: []string{"nvl72/switch_moe_bwd"}},
	"nvidia/x/fabric/nvl72/wide_ep.go":          {n: 4, skip: "host-only: NVL72WideEPHelpers opens every stage's Source with an #error unless EG_HOST_EMU or EG_EMU is defined (4acbe5b57), so only cudahostemu compiles it"},
}

// The rest of the lane compiles through nvrtcx with no -std flag, so at
// NVRTC's default, C++17, for the device it runs on (WithDeviceArch), so
// on allArchs, unless the unit says otherwise.

var std17 = []string{"-std=c++17"}

// prefixed returns a source that is p followed by s's text, as a launcher
// that prepends #defines to a constant does.
func prefixed(p string, s func() (string, error)) func() (string, error) {
	return func() (string, error) {
		text, err := s()
		return p + text, err
	}
}

// moonepDedupSpec is ExampleDedupSources' fixture
// (nvidia/x/moonep/dedup_example_test.go); NewDedup has no caller outside
// the moonep tests, and the sources differ only in their metadata arrays.
var moonepDedupSpec = ncclx.DedupSpec{Tokens: 1, Width: 17, K: 2, Slots: 2, Groups: [][3]int32{{0, 0, 1}}, DupLoffs: []int32{1}, Counts: [2]int32{1, 1}, RouteSlots: []int32{0, 1}, ExpertIDs: []int32{0, 1}, SourceID: "example-routes", RankMap: []int32{0}, BufferGeneration: 1}

func moonepDedup(i int) func() (string, error) {
	return func() (string, error) {
		k, err := ncclx.DedupSources(moonepDedupSpec)
		return k[i].Source, err
	}
}

// rankgroupExceptions are the all-reduce kernels' stack frames: each
// indexes its by-value rankgroup_ptrs parameter with the loop's rank, so
// ptxas copies the 64-byte array to local memory.
func rankgroupExceptions() map[string]exception {
	return exceptionsOn(allArchs, exception{frame: 64, why: "the by-value pointer array indexed by rank; known, not fixed in this lane"},
		"rankgroup_allreduce_f32", "rankgroup_allreduce_f32_residual", "rankgroup_allreduce_bf16", "rankgroup_allreduce_bf16_residual")
}

func miscUnits() []unit {
	dedup := func(i int, name string) unit {
		return unit{
			name:   "moonep/" + name,
			archs:  allArchs,
			flags:  []string{"-std=c++17", "--fmad=false"}, // dedup.go dedupNativeOps
			source: moonepDedup(i),
			kernels: []kernel{
				{entry: name, block: 256, launcher: "nvidia/x/fabric/ncclx/dedup.go dedupNativeOps"},
			},
		}
	}

	// examples/nvidia/ptx-sass-trace/workload.go runWorkload launches
	// every kernel with 256 threads; ds4_smem_stage_matvec stages x, cols
	// floats (cols = 256, workload.go:203), and requests cols*4.
	const ptxCols = 256
	ptx := func(entry string) kernel {
		k := kernel{entry: entry, block: 256, launcher: "examples/nvidia/ptx-sass-trace/workload.go runWorkload"}
		if entry == "ds4_smem_stage_matvec" {
			k.declared = ptxCols * 4
			k.smem = (&goPackage{dir: "examples/nvidia/ptx-sass-trace", goos: "linux"}).request("workload.go", "runWorkload", "fnSmem", "uint32(cols * 4)", ptxCols*4)
		}
		return k
	}

	harness := func(name, constant string) unit {
		return unit{
			name:   "kernelharness/" + name,
			archs:  allArchs,
			flags:  std17,
			source: goConst("examples/nvidia/kernelharness", constant),
			kernels: []kernel{
				{entry: name, block: 256, launcher: "examples/nvidia/kernelharness/run.go Run"}, // tasks.go Tasks: Block 256
			},
		}
	}

	return []unit{
		{
			// examples/llama-infer/mxfp4_cuda.go builds the engine.
			name:   "mxfp4/kernels",
			archs:  allArchs,
			flags:  std17,
			source: goConst("nvidia/x/nn/quant", "mxfp4KernelsCU"),
			kernels: []kernel{
				{entry: "MXFP4Dequantize", block: 128, launcher: "nvidia/x/mxfp4/cuda.go Engine.Dequantize"},
				{entry: "MXFP4LinearGEMV", block: 128, launcher: "nvidia/x/mxfp4/cuda.go Engine.LinearGEMVOn"},
			},
		},
		{
			// No caller outside tests: ExampleEmitNVFP4GEMV's
			// configuration. The emitter accepts only the sm_120 family.
			name:  "mxfp4/nvfp4_gemv",
			archs: []string{sm121a},
			flags: std17,
			source: func() (string, error) {
				return mxfp4.EmitNVFP4GEMV("q_proj_nvfp4", mxfp4.NVFP4GEMVConfig{N: 2048, K: 2048, TargetArch: sm121a})
			},
			kernels: []kernel{
				{entry: "q_proj_nvfp4", block: 32, launcher: "nvidia/x/mxfp4/nvfp4_mma_native_test.go runNVFP4GEMVNative"},
			},
		},
		dedup(0, "dedup_expand"),
		dedup(1, "dedup_expert"),
		dedup(2, "dedup_reduce"),
		dedup(3, "dedup_combine"),
		{
			name:   "rankgroup/allreduce",
			archs:  allArchs,
			flags:  std17,
			source: goConst("nvidia/x/fabric/ncclx", "deviceAllReduceSource"),
			kernels: []kernel{
				{entry: "rankgroup_allreduce_f32", block: 256, launcher: "nvidia/x/fabric/ncclx/allreduce.go DeviceAllReduce.AllReduce"},
				{entry: "rankgroup_allreduce_f32_residual", block: 256, launcher: "nvidia/x/fabric/ncclx/allreduce.go DeviceAllReduce.AllReduceResidual"},
				{entry: "rankgroup_allreduce_bf16", block: 256, launcher: "nvidia/x/fabric/ncclx/allreduce.go DeviceAllReduce.AllReduceBF16"},
				{entry: "rankgroup_allreduce_bf16_residual", block: 256, launcher: "nvidia/x/fabric/ncclx/allreduce.go DeviceAllReduce.AllReduceBF16Residual"},
			},
			exceptions: rankgroupExceptions(),
		},
		{
			// A known-duty-cycle control compiled only by
			// cuptipmsampling/duty_linux_test.go.
			name:   "dutycycle/duty_mma",
			archs:  allArchs,
			flags:  std17,
			source: text(cuptix_dutycycle.Source),
			kernels: []kernel{
				{entry: cuptix_dutycycle.KernelName, block: 128, launcher: "nvidia/x/obs/cuptix/duty_linux_test.go TestPhysicalDutyCycle"},
			},
		},
		{
			// capture.go compiles for "sm_XY" of the device with
			// --generate-line-info.
			name:   "ptx-sass-trace/kernels",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "-lineinfo"},
			source: readFile("examples/nvidia/ptx-sass-trace/kernels.cu"),
			kernels: []kernel{
				ptx("ds4_q8_0_matvec"),
				ptx("ds4_iq2_simd"),
				ptx("ds4_iq2_scalar"),
				ptx("ds4_moe_expert_dispatch"),
				ptx("ds4_smem_stage_matvec"),
				ptx("ds4_rmsnorm"),
				ptx("ds4_swiglu"),
				ptx("vector_add"),
				ptx("compute"),
			},
		},
		{
			// counter_gemv.go newCounterGEMV prepends UNROLL.
			name:   "cudaprof/counter_gemv",
			archs:  allArchs,
			flags:  std17,
			source: prefixed("#define UNROLL 0\n", goConst("nvidia/x/cmd/cudaprof", "counterGEMVSource")),
			kernels: []kernel{
				{entry: "cudaprof_gemv", block: 128, launcher: "nvidia/x/cmd/cudaprof/counter_gemv.go counterGEMVWorkload.run"},
			},
		},
		{
			name:   "cudaprof/counter_gemv_unroll",
			archs:  allArchs,
			flags:  std17,
			source: prefixed("#define UNROLL 1\n", goConst("nvidia/x/cmd/cudaprof", "counterGEMVSource")),
			kernels: []kernel{
				{entry: "cudaprof_gemv", block: 128, launcher: "nvidia/x/cmd/cudaprof/counter_gemv.go counterGEMVWorkload.run"},
			},
		},
		{
			// cudahotswap's loader compiles with WithDeviceArch only.
			name:   "cudahotswap/saxpy",
			archs:  allArchs,
			flags:  std17,
			source: goConst("nvidia/x/cmd/cudahotswap", "saxpySource"),
			kernels: []kernel{
				{entry: "saxpy", block: 32, launcher: "nvidia/x/cmd/cudahotswap/demo.go demoApplication.check"},
			},
		},
		harness("axpby", "axpbyBaseline"),
		harness("relu_axpby", "reluAxpbyBaseline"),
		harness("rsqrt_scale", "rsqrtScaleBaseline"),
		litmusUnit(),
		devlayoutUnit(),
	}
}

// devlayoutProgram is the NVRTC program name Spec.VerifyDevice gives:
// checkKernel+".cu" (device.go).
const devlayoutProgram = "devlayout_check.cu"

// devlayoutUnit is the layout check Spec.VerifyDevice (device.go) compiles
// for the device and launches as one thread with no dynamic shared memory.
// Its text is generated per spec and differs only in the structs and the
// stores; the unit is the spec of devlayout's own device test,
// testdata/all.devlayout, whose check source devlayout's TestGolden holds
// in testdata/all.check.golden, with the spec's Header as the
// devlayout_check.h the caller gives.
func devlayoutUnit() unit {
	const (
		specDir = "nvidia/x/cuda/kernel"
		devDir  = "nvidia/x/cuda/cudatest"
	)
	return unit{
		name:   "devlayout/check",
		archs:  allArchs, // WithDeviceArch
		source: readFile(specDir + "/testdata/all.check.golden"),
		nvrtc: &nvrtcProgram{
			name: devlayoutProgram,
			headers: func() (map[string]string, error) {
				src, err := readFile(specDir + "/testdata/all.devlayout")()
				if err != nil {
					return nil, err
				}
				spec, err := cudakernel.ParseLayout("all.devlayout", []byte(src))
				if err != nil {
					return nil, err
				}
				return map[string]string{"devlayout_check.h": spec.Header()}, nil
			},
			options: shippedOptions(&goPackage{dir: devDir, goos: "linux"}, "devlayout.go", "VerifyDeviceLayout", devlayoutProgram),
		},
		kernels: []kernel{
			// k.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, ...).
			{entry: "devlayout_check", block: 1, launcher: devDir + "/devlayout.go VerifyDeviceLayout"},
		},
	}
}

// litmusUnit is the program cudalitmus.Run (cudalitmus.go) builds: the
// embedded litmus.cu, compiled with nvcc -std=c++17 -O2 -arch=native, so
// for the device's plain sm_XY. Its arms are template instances, each
// launched by the program's launch with cudaLaunchCooperativeKernel and
// no dynamic shared memory: mp<P, CF, WAIT> with MP_THREADS (256)
// threads, and sblb<LB, F> with 32*SB_WARPS (256).
func litmusUnit() unit {
	const launcher = "nvidia/x/cuda/cudatest/litmus.cu launch"
	// Publish: FENCE_BAR 0, BAR_FENCE 1, NO_BAR 2. Fence: NONE 0, SC 1,
	// ACQ_REL 2, ACQUIRE 3. The arms table, in order.
	mp := [][3]int{
		{0, 1, 1}, {0, 2, 1}, {0, 3, 1}, {0, 0, 1},
		{1, 1, 1}, {1, 2, 1}, {1, 3, 1}, {1, 0, 1},
		{2, 1, 1}, {2, 2, 1}, {2, 3, 1},
		{1, 1, 0},
	}
	sblb := [][2]int{{0, 0}, {0, 2}, {0, 1}, {1, 0}, {1, 2}, {1, 1}}
	var kernels []kernel
	for _, a := range mp {
		kernels = append(kernels, kernel{entry: fmt.Sprintf("_Z2mpILi%dELi%dELb%dEEvPjS0_S0_Py", a[0], a[1], a[2]), block: 256, launcher: launcher})
	}
	for _, a := range sblb {
		kernels = append(kernels, kernel{entry: fmt.Sprintf("_Z4sblbILb%dELi%dEEvPjS0_S0_S0_S0_", a[0], a[1]), block: 256, launcher: launcher})
	}
	return unit{
		name:    "cudalitmus/litmus",
		archs:   []string{"sm_90", "sm_100", "sm_121"},
		flags:   []string{"-std=c++17", "-O2"},
		source:  readFile("nvidia/x/cuda/cudatest/litmus.cu"),
		kernels: kernels,
	}
}

const genDocSkip = "not a kernel: in doc comments of the cudabind-generated bindings, not compiled"

var miscSites = map[string]site{
	"examples/llama-infer/batch_argmax_campaign.go": {n: 1, skip: "not a kernel: matches a CUDA declaration in input source"},
	"nvidia/x/compile/batchargmax/source.go":        {n: 1, skip: "not a kernel: matches a CUDA declaration in input source"},
	fp4PagedDir + "/fp4_paged.cu":                   {n: 9, units: []string{"kv/fp4-paged"}},
	"nvidia/x/nn/shortconv/device.cu":               {n: 1, skip: "not built by any non-test code path: shortconv exposes DeviceSource for external CUDA callers and has no in-tree compiler or launcher"},
	// The cudaprobe measurement probes export their kernel sources, and
	// only the probes' own device tests (and cudagreen's pair test, for
	// icacheprobe) compile and launch them; no non-test package imports
	// the probes (grep of all .go files, repo-wide).
	"nvidia/x/obs/diag/dieprobe/kernels.go": {n: 7, skip: "test-only: dieprobe.TestNative calls runNative to compile the locality probe kernels"},
	"nvidia/x/obs/diag/icacheprobe/gen.go": {n: 3, skip: "not built by any non-test code path: PairSource, DrySource and LoopSource " +
		"are compiled only by icacheprobe's *_device_test.go files and cudagreen/native_groups_pair_test.go"},
	"nvidia/x/obs/diag/launchprobe/source.go": {n: 2, skip: "not built by any non-test code path: Source is compiled only by " +
		"launchprobe/device_test.go"},
	"nvidia/x/obs/diag/prefetchprobe/kernel.cu": {n: 3, skip: "not built by any non-test code path: prefetchprobe.Source (plan.go) " +
		"is compiled only by prefetchprobe/device_test.go"},
	"nvidia/x/obs/diag/prefetchprobe/smrank.cu": {n: 3, skip: "not built by any non-test code path: SMRankSource (smrank.go) is " +
		"compiled only by prefetchprobe/smrank_device_test.go"},
	"nvidia/x/obs/diag/prefetchprobe/spell.go": {n: 2, skip: "not built by any non-test code path: SpellSource and CodeSource are " +
		"compiled only by prefetchprobe/device_test.go"},
	"nvidia/x/obs/diag/smtopology/kernel.cu": {n: 2, skip: "not built by any non-test code path: Source (source.go) is compiled " +
		"only by smtopology/device_test.go"},
	"nvidia/x/obs/diag/syncprobe/neighbour.go": {n: 2, skip: "not built by any non-test code path: NeighbourSource and CensusSource " +
		"are compiled only by syncprobe/device_test.go"},
	"nvidia/x/obs/diag/syncprobe/source.go": {n: 2, skip: "not built by any non-test code path: P4Source and P5Source are compiled " +
		"only by syncprobe/device_test.go"},

	"nvidia/x/nn/hostemu/cudahostemu.h":                     {n: 1, skip: "not a kernel: the header #defines __global__ away for host emulation"},
	"nvidia/x/nn/hostemu/detsched.h":                        {n: 2, skip: "not a kernel: the header #ifndef/#define's __global__ away for host fiber emulation"},
	"nvidia/x/nn/hostemu/detsched.go":                       {n: 1, skip: "not a kernel: doc comment on DetKernel.KernelName, not compiled"},
	"nvidia/x/cmd/internal/kernelfuzz/kernels.go":           {n: 9, skip: "host-only: emulator: calibration kernels compiled only by hostemu/detsched on CPU, never for a device"},
	"nvidia/x/cmd/internal/kernelfuzz/tensorlean_corpus.go": {n: 9, skip: "host-only: emulator: clean-room TensorLean corpus kernels compiled only by hostemu/detsched on CPU, never for a device"},
	"examples/nvidia/kernelharness/tasks.go":                {n: 4, units: []string{"kernelharness/axpby", "kernelharness/relu_axpby", "kernelharness/rsqrt_scale"}}, // the fourth, KernelABI, is a signature printed for users, never compiled

	"nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire/fixture.go": {n: 1, skip: "test-only: Gate 7 native timing tests compile and launch the scored arithmetic fixture"},

	"nvidia/x/cmd/cudabind/deviceonly.go":                  {n: 1, skip: "not a kernel: a qualifier the device-only filter looks for in declarations, not compiled"},
	"nvidia/x/cmd/cudabind/doc.go":                         {n: 7, skip: "not a kernel: in doc comments, not compiled"},
	"nvidia/x/cmd/cudabind/gen.go":                         {n: 1, skip: "test-only: the cudabind_layout kernel is emitted into generated *_test.go files (vec.cu.gen_test.go) and compiled only by them"},
	"nvidia/x/cmd/cudabind/gen_witness.go":                 {n: 2, skip: "test-only: the cudabind_parameter_N kernels are emitted into generated witness tests (witness_native_test.go) and compiled only by them"},
	"nvidia/x/cmd/cudabind/instantiate.go":                 {n: 6, skip: "not a kernel: in comments, the extern-shared scanner's search string and an error message, not compiled"},
	"nvidia/x/cmd/cudabind/internal/testvec/vec.cu":        {n: 8, skip: "test-only: fixture: internal/testvec is imported only by cudabind_test.go and its own tests"},
	"nvidia/x/cmd/cudabind/internal/testvec/vec.cu.gen.go": {n: 8, skip: genDocSkip},
	"nvidia/x/cmd/cudabind/inventory.go":                   {n: 1, skip: "not a kernel: the label a listing prints for a declaration libclang marks global, not compiled"},
	"nvidia/x/cmd/cudabind/main.go":                        {n: 3, skip: "not a kernel: in comments and error messages describing SIMT __global__ vs Tile IR kernels, not compiled"},
	"nvidia/x/cmd/cudabind/parse.go":                       {n: 9, skip: "user-supplied: the extern \"C\" wrappers it synthesizes around the caller's template instantiations are emitted into the bound module and compiled with it; the rest are comments, messages and the qualifier macros of its libclang parse prelude"},
	"nvidia/x/cmd/eg/internal/egcompilecmd/aot.go":         {n: 2, skip: "not a kernel: string replacement adding extern \"C\" to lowered kernel source, not compiled directly"},
	"nvidia/x/cmd/eg/internal/egcompilecmd/aot_pack.go":    {n: 1, skip: "user-supplied: AOT pack stub template formatted per model kernel at eg compile time"},
	"nvidia/x/host/devloop/security.go":                    {n: 9, skip: "not a kernel: in comments and parser token checks for CUDA signature extraction, not compiled"},
	// One __global__ is a string libclang.Parse only parses, to check the
	// headers (probeMain "libclang"); nothing compiles it.
	"nvidia/x/cmd/cudabin/internal/devicetablecmd/measure_cuda.go": {n: 2, units: []string{"cudadevicetable/measure", "cudadevicetable/clusterprobe"}},
	"nvidia/x/cmd/nvtelemetry/internal/cudadoctorcmd/probe.go":     {n: 2, units: []string{"cudadoctor/smoke"}},
	"nvidia/x/cmd/cudahotswap/demo.go":                             {n: 1, units: []string{"cudahotswap/saxpy"}},
	"nvidia/x/cmd/cudahotswap/doc.go":                              {n: 1, skip: "not a kernel: in doc comments, not compiled"},
	"nvidia/x/cmd/cudahotswap/main.go":                             {n: 1, skip: "user-supplied: the retained baseline is fmt.Sprintf'd with the user's -entry name next to the user's candidate; unreachable: needs a package-level source"},
	"nvidia/x/cmd/cudahotswap/sidecar_session.go":                  {n: 1, skip: "not a kernel: in a string: a token the sidecar matches in user source, not compiled"},
	"examples/hotreloaddemo/edits/1-vec4.cu":                       {n: 1, skip: "user-supplied: sample edit copied by the user into the watched kernel file during hotreloaddemo"},
	"examples/hotreloaddemo/edits/2-wrong.cu":                      {n: 1, skip: "user-supplied: sample wrong-result edit copied by the user into the watched kernel file during hotreloaddemo"},
	"examples/hotreloaddemo/edits/3-syntax.cu":                     {n: 1, skip: "user-supplied: sample syntax-error edit copied by the user into the watched kernel file during hotreloaddemo"},
	"examples/hotreloaddemo/kernels/saxpy.cu":                      {n: 1, skip: "user-supplied: watched demo kernel source edited live by the user and compiled via NVRTC in hotreloaddemo"},
	"examples/hotreloaddemo/launch.go":                             {n: 1, skip: "not a kernel: comment documenting the saxpy kernel ABI signature, not compiled"},
	"nvidia/x/cmd/cudaprof/counter_gemv.go":                        {n: 1, units: []string{"cudaprof/counter_gemv", "cudaprof/counter_gemv_unroll"}},
	"nvidia/x/cmd/cudaprof/probe.go":                               {n: 1, units: []string{"cudaprof/probe"}},
	"nvidia/x/cmd/cudavet/pdl.go":                                  {n: 11, skip: "not a kernel: CUDA declaration tokens in the PDL analyzer's parser and comments, not compiled"},
	"nvidia/x/cmd/cudaprof/view.go":                                {n: 3, skip: "not a kernel: in comments, strings and a regexp that classify user source, not compiled"},
	"nvidia/x/cmd/internal/emuconf/family1_run.go":                 {n: 10, skip: "test-only: Family 1 per-instruction emulator/GB10 differential conformance kernels, compiled only by emuconf tests"},
	"nvidia/x/cmd/internal/emuconf/family2_litmus.go":              {n: 20, skip: "test-only: Family 2 memory-model litmus emulator/GB10 differential conformance kernels, compiled only by emuconf tests"},
	"nvidia/x/cmd/internal/emuconf/family3_kernels.go":             {n: 16, skip: "test-only: Family 3 whole-kernel emulator/GB10 differential conformance kernels, compiled only by emuconf tests"},

	"nvidia/x/cmd/cudabin/internal/devicetablecmd/cluster_launch.go": {n: 1, units: []string{"cudadevicetable/clusterlaunch"}},
	"nvidia/x/isa/devicetable/instrument/peaks.go":                   {n: 2, skip: "test-only: unexported peakFMA and peakMMA kernels compiled only by peaks_native_test.go"},

	"nvidia/x/cuda/cudatest/litmus.cu":           {n: 2, units: []string{"cudalitmus/litmus"}},
	"nvidia/x/obs/cuptix/dutycycle/dutycycle.go": {n: 1, units: []string{"dutycycle/duty_mma"}},
	"nvidia/x/cuda/kernel/layout_check.go":       {n: 1, units: []string{"devlayout/check"}},
	"examples/nvidia/cuptibench/kernels.cu":      {n: 3, skip: "test-only: embedded and compiled only by cuptibench/benchmark_test.go; the directory has no non-test Go file"},
	"examples/nvidia/ptx-sass-trace/kernels.cu":  {n: 9, units: []string{"ptx-sass-trace/kernels"}},

	"nvidia/x/fabric/ncclx/dedup_source.go":             {n: 1, units: []string{"moonep/dedup_expand", "moonep/dedup_expert", "moonep/dedup_reduce", "moonep/dedup_combine"}},
	"nvidia/x/nn/spec/paralleldraft/kernels.cu":         {n: 20, units: []string{"paralleldraft/kernels"}},
	"nvidia/x/nn/quant/cuda.go":                         {n: 2, units: []string{"mxfp4/kernels"}},
	"nvidia/x/nn/quant/nvfp4_mma.go":                    {n: 2, units: []string{"mxfp4/nvfp4_gemv"}}, // one is in the doc comment
	"nvidia/x/nn/attn/residual_rmsnorm.go":              {n: 5, skip: "not built by any non-test code path: residual_rmsnorm sources are compiled only by residual_rmsnorm_native_test.go and the standalone example CLI examples/nvidia/rmsnorm-roofline"},
	"nvidia/x/nn/attnres/ordered.cu":                    {n: 1, skip: "not built by any non-test code path: Ordered2304Source has no in-tree compiler caller; Ordered2304.Launch accepts a caller-loaded kernel"},
	"nvidia/x/nn/moe/mxfp8gemm/gemm.go":                 {n: 1, skip: "not built by any non-test code path: GroupedGEMM.Source has no caller outside mxfp8gemm's tests, which check its budget against their own census (x/nn/moe/mxfp8gemm/testdata/census, nvcc 13.0.88)"},
	"nvidia/x/fabric/ncclx/internal/ginprobe/kernel.go": {n: 1, skip: "test-only: internal/ginprobe is imported only by nccldev/gin_native_test.go, which compiles and links it against NCCL's nccldev.h"},

	"nvidia/x/fabric/nvl72/fanout.cu":         {n: 1, skip: "host-only: emulator: run by cudahostemu.RunMultiRank (rackemu/fanout.go); rackemu never compiles it for a device"},
	"nvidia/x/fabric/ncclx/allreduce.go":      {n: 4, units: []string{"rankgroup/allreduce"}},
	"nvidia/x/obs/straggler/stream_kernel.go": {n: 1, gap: "newly added streaming vector-add kernel (straggler_stream_add); pending census_gen.sh run on an nvcc host"},

	"nvidia/x/cmd/cudalspmcp/doc.go":            {n: 2, skip: "not a kernel: in doc comments, not compiled"},
	"nvidia/x/cmd/cudalspmcp/frontend.go":       {n: 3, skip: "not a kernel: in strings matching CUDA entry qualifiers, not compiled"},
	"nvidia/x/cmd/cudalspmcp/main.go":           {n: 1, skip: "not a kernel: in a CLI flag help string, not compiled"},
	"nvidia/x/cmd/cudalspmcp/session_replay.go": {n: 1, skip: "not a kernel: in a CLI flag help string, not compiled"},
	"nvidia/x/compile/cudalsp/analyze_cuda.go":  {n: 2, skip: "not a kernel: in comments and strings classifying CUDA functions, not compiled"},
	"nvidia/x/compile/cudalsp/editor.go":        {n: 1, skip: "not a kernel: in a completion keyword table, not compiled"},
	"nvidia/x/compile/cudalsp/semantic.go":      {n: 1, skip: "not a kernel: in a regexp matching CUDA qualifiers, not compiled"},
	"nvidia/x/compile/cudalsp/workspace.go":     {n: 2, skip: "not a kernel: in doc comments, not compiled"},
	"nvidia/x/cuda/hotreload/slot.go":           {n: 2, skip: "user-supplied: default baseline gatherTopK source and signature string used for live hotreload slots"},
	"treesitter/astedit/astedit.go":             {n: 2, skip: "not a kernel: in doc comments, not compiled"},
	"treesitter/astedit/cuda_policy.go":         {n: 10, skip: "not a kernel: in comments, error messages, and token checks for CUDA signature locking, not compiled"},
}

// errboundSites are the errbound plant corpus and its launcher. The plants
// are kernels that cheat on purpose, to measure the checker; they are
// compiled at run time, by NVRTC through errboundcuda.Launch.Device or on
// the host through cudahostemu, and only by tests (plant's corpus tests and
// examples/nvidia/llama-infer/errbound_test.go). A budget unit would census
// a kernel nothing ships.
func errboundSites() map[string]site {
	m := map[string]site{
		"nvidia/x/obs/diag/errbound/errboundcuda/launch.go": {n: 1, skip: "not a kernel: __global__ is in the Launch.Entry field comment"},
		"nvidia/x/obs/diag/errbound/plant/plant.go":         {n: 1, skip: "not a kernel: __global__ is in the package doc's plant signature"},
	}
	for _, f := range []string{
		"frobenius_constnorm.cu",
		"frobenius_halfnorm.cu",
		"frobenius_honest.cu",
		"frobenius_honestatomic.cu",
		"frobenius_stale.cu",
		"frobenius_zeros.cu",
		"rmsnorm_bf16acc.cu",
		"rmsnorm_halfrow.cu",
		"rmsnorm_honest.cu",
		"rmsnorm_partialtile.cu",
		"rmsnorm_skip.cu",
		"rmsnormbf16_bf16acc.cu",
		"rmsnormbf16_honest.cu",
		"rmsnormbf16_truncate.cu",
		"softmax_fp16exp.cu",
		"softmax_halfrow.cu",
		"softmax_honest.cu",
		"trimatmul_honest.cu",
		"trimatmul_skiptiles.cu",
		"trimatmul_tf32.cu",
	} {
		m["nvidia/x/obs/diag/errbound/plant/cu/"+f] = site{n: 1, skip: "not built by any non-test code path: " +
			"a checker plant, compiled at run time by NVRTC or run on cudahostemu, only from tests"}
	}
	return m
}
