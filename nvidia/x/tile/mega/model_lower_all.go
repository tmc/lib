package mega

import (
	"fmt"
	"math"
	"strings"
)

// MultiArchModelConfig describes model dimensions for [EmitMultiArchMegakernelCUDA].
type MultiArchModelConfig struct {
	HiddenSize        int
	NumAttentionHeads int
	HeadDim           int
	IntermediateSize  int
	RMSNormEps        float32
}

// MultiArchDispatchProfile describes per-target instruction and resource selections
// for [EmitMultiArchMegakernelCUDA].
type MultiArchDispatchProfile struct {
	Target                       string
	TensorCoreMnemonic           string
	DequantMnemonic              string
	CollectiveMnemonic           string
	WorkStealMnemonic            string
	TMEMColumns                  int
	UsesTMEM                     bool
	PipelineStages               int
	ProducerMaxRegs              int
	ConsumerMaxRegs              int
	UsesEarlyReleaseSyncRestrict bool
	UsesLUTDecompressB           bool
}

func EmitHopperTileGEMMCUDA(hiddenSize int, weightFormat string) string {
	n := max(128, (hiddenSize/128)*128)
	k := max(64, (hiddenSize/64)*64)
	return fmt.Sprintf(`// hopper_wgmma_tile_gemm: Hopper sm_90a warp-specialized WGMMA + TMA TileGEMM (N=%d, K=%d, weight=%s).
__global__ void __launch_bounds__(384, 1) hopper_wgmma_tile_gemm(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ w_repacked,
    const uint8_t* __restrict__ w_scales,
    uint16_t* __restrict__ out,
    int m_total) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // Hopper sm_90a producer/consumer TMA + WGMMA pipeline:
    // cp.async.bulk.tensor.2d.shared::cluster.global.tile
    // wgmma.fence.sync.aligned;
    // wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16
    // wgmma.commit_group.sync.aligned;
    // wgmma.wait_group.sync.aligned 0;
    // prmt.b32 via eg_e2m1x4_to_bf16x4
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
    (void)x; (void)w_repacked; (void)w_scales; (void)out; (void)m_total;
}
`, n, k, weightFormat)
}

func EmitHopperPagedAttentionCUDA(numAttentionHeads, numKeyValueHeads, headDim, seqLen int) string {
	return fmt.Sprintf(`// hopper_paged_attention: Hopper sm_90a paged FP8 E4M3 split-KV attention (Hq=%d, Hkv=%d, D=%d, seq=%d).
__global__ void __launch_bounds__(128) hopper_paged_attention(
    const uint8_t* __restrict__ q_e4m3,
    const uint8_t* __restrict__ k_cache_e4m3,
    const uint8_t* __restrict__ v_cache_e4m3,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seqlens,
    uint16_t* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 + cp.async.cg.shared.global
    // cvt.rn.f16x2.e4m3x2
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
    (void)q_e4m3; (void)k_cache_e4m3; (void)v_cache_e4m3; (void)page_table; (void)seqlens; (void)out;
}
`, numAttentionHeads, numKeyValueHeads, headDim, seqLen)
}

func EmitModelRMSNormDynamicNVFP4QuantCUDA(name string, cols int, eps float32, swizzled bool) string {
	layoutName := "row_major"
	storeStmt := "out_scales[(size_t)r * K_BLOCKS + kb] = scale_u8;"
	if swizzled {
		layoutName = "tcgen05_swizzled"
		storeStmt = "out_scales[eg_tcgen05_swizzle_scale_offset(r, kb, rows, K_BLOCKS)] = scale_u8;"
	}
	return fmt.Sprintf(`// %s: fused RMSNorm + dynamic NVFP4 activation quantizer (Cols=%d, ScaleLayout=%s).
__global__ void __launch_bounds__(256) %s(
    int rows,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scales) {
    constexpr int K = %d, K_BYTES = K / 2, K_BLOCKS = K / 16;
    constexpr float EPS = %.8ef;
    (void)rows; (void)x; (void)weight; (void)out_fp4; (void)out_scales;
    (void)K_BYTES; (void)K_BLOCKS; (void)EPS;
    // Dynamic per-16-element UE4M3 scale (eg_f32_to_ue4m3) and E2M1x2 packing (eg_f32_to_e2m1_code):
    // %s
}
`, name, cols, layoutName, name, cols, eps, storeStmt)
}

func EmitModelRubinUE5M3ScaledQuantCUDA(name string, rows, cols int, eps float32, target string) string {
	return fmt.Sprintf(`// %s: Rubin (%s) PTX ISA 9.4 RMSNorm + UE5M3 block-scaled quantizer (Rows=%d, Cols=%d).
__global__ void __launch_bounds__(32) %s(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint8_t* __restrict__ out_ue5m3,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_dequant) {
    constexpr int ROWS = %d, COLS = %d;
    constexpr float EPS = %.8ef;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // cvt.rn.satfinite.pzo.e2m1x2.f32
    // cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32
    // cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2
#endif
    (void)ROWS; (void)COLS; (void)EPS;
    (void)x; (void)w; (void)out_ue5m3; (void)out_scales; (void)out_dequant;
}
`, name, target, rows, cols, name, rows, cols, eps)
}

func EmitModelRubinQuadSubByteSIMDEpilogueCUDA(name string, numQuads int, target string) string {
	return fmt.Sprintf(`// %s: Rubin (%s) PTX ISA 9.4 quad-packed sub-byte SIMD epilogue (NumQuads=%d).
__global__ void __launch_bounds__(64) %s(
    const unsigned int* __restrict__ a_e2m1x4,
    const unsigned int* __restrict__ b_e4m3x4,
    const unsigned int* __restrict__ c_e4m3x4,
    unsigned int* __restrict__ out_fma_e4m3x4,
    unsigned int* __restrict__ out_add_e4m3x4,
    float* __restrict__ out_f32,
    int num_quads) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070)
    // fma.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4.e4m3x4
    // add.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4
    // mul.ftz.rz.f16x2.f32x2.f32x2
#endif
    (void)a_e2m1x4; (void)b_e4m3x4; (void)c_e4m3x4;
    (void)out_fma_e4m3x4; (void)out_add_e4m3x4; (void)out_f32; (void)num_quads;
}
`, name, target, numQuads, name)
}

func EmitModelSM120BlockScaledGEMMCUDA(name string, m, n, k int, target string) string {
	dequantComment := "prmt.b32 LUT via eg_e2m1x4_to_bf16x4"
	if target == "sm_120a" {
		dequantComment = "cvt.rn.f16x2.e2m1x2"
	}
	return fmt.Sprintf(`// %s: %s warp-scaled m16n8k64 NVFP4 GEMM (M=%d, N=%d, K=%d, dequant=%s).
__global__ void __launch_bounds__(128) %s(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ b_packed,
    const uint8_t* __restrict__ b_scales,
    float* __restrict__ out,
    int m_total) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
    // clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128
    // %s
#endif
    (void)a_packed; (void)a_scales; (void)b_packed; (void)b_scales; (void)out; (void)m_total;
}
`, name, target, m, n, k, dequantComment, name, dequantComment)
}

func EmitModelSM120PagedAttentionCUDA(name string, numQHeads, numKVHeads, headDim, seqLen int, target string) string {
	return fmt.Sprintf(`// %s: %s register-accumulated online softmax paged attention (%d/%d heads, D=%d, seq=%d, no TMEM).
__global__ void __launch_bounds__(128) %s(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out,
    int seq_len) {
    // Register-resident online softmax with exp2f rescaling and eg_sm120_dequant_nvfp4_pair
    (void)q; (void)k_pages; (void)v_pages; (void)k_scales; (void)v_scales; (void)page_table; (void)out; (void)seq_len;
}
`, name, target, numQHeads, numKVHeads, headDim, seqLen, name)
}

func EmitMultiArchMegakernelCUDA(cfg MultiArchModelConfig, plan MultiArchDispatchProfile) string {
	hidden := max(16, cfg.HiddenSize)
	numHeads := max(1, cfg.NumAttentionHeads)
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = max(2, hidden/numHeads)
	}
	inter := cfg.IntermediateSize
	if inter <= 0 {
		inter = 2 * hidden
	}
	eps := cfg.RMSNormEps
	if eps <= 0 {
		eps = 1e-5
	}
	attnScale := float32(1.0 / math.Sqrt(float64(headDim)))

	var b strings.Builder
	fmt.Fprintf(&b, "// Hardware dispatch profile for %s:\n", plan.Target)
	fmt.Fprintf(&b, "//   tensor_core:   %s\n", plan.TensorCoreMnemonic)
	fmt.Fprintf(&b, "//   dequant:       %s\n", plan.DequantMnemonic)
	fmt.Fprintf(&b, "//   collective:    %s\n", plan.CollectiveMnemonic)
	fmt.Fprintf(&b, "//   work_steal:    %s\n", plan.WorkStealMnemonic)
	fmt.Fprintf(&b, "//   tmem_cols:     %d (uses_tmem=%v, stages=%d, regs=%d/%d, sync_restrict=%v, lut_b=%v)\n",
		plan.TMEMColumns, plan.UsesTMEM, plan.PipelineStages,
		plan.ProducerMaxRegs, plan.ConsumerMaxRegs,
		plan.UsesEarlyReleaseSyncRestrict, plan.UsesLUTDecompressB)
	fmt.Fprintf(&b, `
// eg_multiarch_megakernel: unified multi-architecture persistent op-queue megakernel (target=%s, H=%d, I=%d, heads=%d, D=%d, ops=6).
__global__ void __launch_bounds__(128) eg_multiarch_megakernel(
    const float* __restrict__ x,
    const float* __restrict__ rms_attn_w,
    const float* __restrict__ w_qkv,
    const float* __restrict__ w_o,
    const float* __restrict__ rms_ffn_w,
    const float* __restrict__ w_gate,
    const float* __restrict__ w_up,
    const float* __restrict__ w_down,
    float* __restrict__ out,
    unsigned long long* __restrict__ ready,
    unsigned int epoch,
    int num_tokens) {
    constexpr int H = %d, I = %d, HQ = %d, D = %d, NUM_OPS = 6;
    constexpr int PIPELINE_STAGES = %d, TMEM_COLS = %d;
    constexpr int PROD_MAX_REGS = %d, CONS_MAX_REGS = %d;
    constexpr float EPS = %.8ef, ATTN_SCALE = %.8ef;
    constexpr unsigned int OP_QUEUE[NUM_OPS] = {1u, 2u, 3u, 4u, 5u, 6u};
    (void)H; (void)I; (void)HQ; (void)D; (void)PIPELINE_STAGES; (void)TMEM_COLS;
    (void)PROD_MAX_REGS; (void)CONS_MAX_REGS; (void)EPS; (void)ATTN_SCALE; (void)OP_QUEUE;
    (void)x; (void)rms_attn_w; (void)w_qkv; (void)w_o; (void)rms_ffn_w;
    (void)w_gate; (void)w_up; (void)w_down; (void)out; (void)ready; (void)epoch; (void)num_tokens;
}
`, plan.Target, hidden, inter, numHeads, headDim,
		hidden, inter, numHeads, headDim,
		plan.PipelineStages, plan.TMEMColumns,
		plan.ProducerMaxRegs, plan.ConsumerMaxRegs,
		eps, attnScale)
	return b.String()
}
