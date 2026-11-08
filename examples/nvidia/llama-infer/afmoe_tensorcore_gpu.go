package main

import (
	_ "embed"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

//go:embed afmoe_tensorcore.cu
var afmoeTensorCoreSource string

// AfmoeTensorCoreCUDA returns the embedded CUDA source for the AFMoE roofline
// vectorized GEMV, warp-level m16n8k16 BF16 MMA, MXFP8 E4M3/E8M0 GEMV, and
// persistent tile-scheduled Grouped MoE GEMM kernels.
func AfmoeTensorCoreCUDA() string {
	return afmoeTensorCoreSource
}

// AfmoeTensorCoreKernelNames returns the exported CUDA kernel names in
// afmoe_tensorcore.cu in deterministic registration order.
func AfmoeTensorCoreKernelNames() []string {
	return []string{
		"afmoe_gemv_bf16_vec8",
		"afmoe_gemv_gate_up_bf16_vec8",
		"afmoe_gemv_mxfp8_vec16",
		"afmoe_mma_linear_tokens_bf16",
		"afmoe_grouped_moe_gate_up_mma_bf16",
		"afmoe_grouped_moe_down_mma_bf16",
		"afmoe_grouped_moe_gate_up_mxfp8",
	}
}

// AfmoeTensorCoreKernels holds the resolved CUDA function handles for the
// AFMoE roofline GEMV, Tensor Core MMA, and Grouped MoE GEMM kernels.
type AfmoeTensorCoreKernels struct {
	GemvBF16Vec8            driver.Function
	GemvGateUpBF16Vec8      driver.Function
	GemvMXFP8Vec16          driver.Function
	MMALinearTokensBF16     driver.Function
	GroupedMoEGateUpMMABF16 driver.Function
	GroupedMoEDownMMABF16   driver.Function
	GroupedMoEGateUpMXFP8   driver.Function
}

// ResolveAfmoeTensorCoreKernels looks up all 7 AFMoE Tensor Core and roofline
// GEMV kernels using the caller-provided lookup callback.
func ResolveAfmoeTensorCoreKernels(lookup func(name string) (driver.Function, error)) (*AfmoeTensorCoreKernels, error) {
	if lookup == nil {
		return nil, fmt.Errorf("afmoe tensorcore: nil lookup callback")
	}
	var k AfmoeTensorCoreKernels
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"afmoe_gemv_bf16_vec8", &k.GemvBF16Vec8},
		{"afmoe_gemv_gate_up_bf16_vec8", &k.GemvGateUpBF16Vec8},
		{"afmoe_gemv_mxfp8_vec16", &k.GemvMXFP8Vec16},
		{"afmoe_mma_linear_tokens_bf16", &k.MMALinearTokensBF16},
		{"afmoe_grouped_moe_gate_up_mma_bf16", &k.GroupedMoEGateUpMMABF16},
		{"afmoe_grouped_moe_down_mma_bf16", &k.GroupedMoEDownMMABF16},
		{"afmoe_grouped_moe_gate_up_mxfp8", &k.GroupedMoEGateUpMXFP8},
	} {
		fn, err := lookup(entry.name)
		if err != nil {
			return nil, fmt.Errorf("afmoe tensorcore lookup %s: %w", entry.name, err)
		}
		if fn == 0 {
			return nil, fmt.Errorf("afmoe tensorcore lookup %s: zero function", entry.name)
		}
		*entry.dst = fn
	}
	return &k, nil
}

// EmitGemvBF16Vec8 launches afmoe_gemv_bf16_vec8 with 1 row per CTA and 256
// threads (8 warps, each thread loading 8 BF16 elements per uint4 transaction).
func (k *AfmoeTensorCoreKernels) EmitGemvBF16Vec8(
	weight deviceWeight, x, out cudamem.Slice[float32],
	rows, cols int, roundOutput bool, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GemvBF16Vec8 == 0 || emit == nil {
		return fmt.Errorf("afmoe gemv bf16 vec8: kernel or emitter unavailable")
	}
	if rows <= 0 || cols <= 0 || rows > math.MaxInt32 || cols > math.MaxInt32-255 ||
		rows > math.MaxInt/cols || x.Len() != cols || out.Len() != rows || x.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe gemv bf16 vec8: invalid dimensions or buffers")
	}
	n := rows * cols
	if !afmoeCoreWeight(weight, n) || afmoeCoreOverlap(x.Ptr(), cols*4, out.Ptr(), rows*4) || afmoeCoreOverlap(weight.Ptr(), n*2, out.Ptr(), rows*4) {
		return fmt.Errorf("afmoe gemv bf16 vec8: invalid weight storage or overlapping output")
	}
	round := int32(0)
	if roundOutput {
		round = 1
	}
	return emit(
		cudalaunch.Kernel(k.GemvBF16Vec8).Grid(uint32(rows), 1, 1).Block(256, 1, 1),
		weight, x, out, int32(rows), int32(cols), round,
	)
}

// EmitGemvGateUpBF16Vec8 launches afmoe_gemv_gate_up_bf16_vec8 with 1 row per
// CTA and 256 threads to fuse gate_proj, up_proj, and SwiGLU at M=1 decode.
func (k *AfmoeTensorCoreKernels) EmitGemvGateUpBF16Vec8(
	x cudamem.Slice[float32], gate, up deviceWeight, activation cudamem.Slice[float32],
	hidden, intermediate int, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GemvGateUpBF16Vec8 == 0 || emit == nil {
		return fmt.Errorf("afmoe gemv gate_up bf16 vec8: kernel or emitter unavailable")
	}
	if hidden <= 0 || intermediate <= 0 || hidden > 32768 || intermediate > 32768 ||
		x.Len() != hidden || activation.Len() != intermediate || x.Ptr() == 0 || activation.Ptr() == 0 {
		return fmt.Errorf("afmoe gemv gate_up bf16 vec8: invalid dimensions or buffers")
	}
	n := hidden * intermediate
	if !afmoeCoreWeight(gate, n) || !afmoeCoreWeight(up, n) ||
		afmoeCoreOverlap(x.Ptr(), hidden*4, activation.Ptr(), intermediate*4) ||
		afmoeCoreOverlap(gate.Ptr(), n*2, activation.Ptr(), intermediate*4) ||
		afmoeCoreOverlap(up.Ptr(), n*2, activation.Ptr(), intermediate*4) {
		return fmt.Errorf("afmoe gemv gate_up bf16 vec8: invalid weight storage or overlapping output")
	}
	return emit(
		cudalaunch.Kernel(k.GemvGateUpBF16Vec8).Grid(uint32(intermediate), 1, 1).Block(256, 1, 1),
		x, gate, up, activation, int32(hidden), int32(intermediate),
	)
}

// EmitGemvMXFP8Vec16 launches afmoe_gemv_mxfp8_vec16 with 1 row per CTA and 256
// threads for MXFP8 (E4M3 weights + E8M0 per-32 block scales) GEMV on GB300.
func (k *AfmoeTensorCoreKernels) EmitGemvMXFP8Vec16(
	weightE4M3, scaleE8M0 cudamem.Slice[uint8], x, out cudamem.Slice[float32],
	rows, cols int, roundOutput bool, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GemvMXFP8Vec16 == 0 || emit == nil {
		return fmt.Errorf("afmoe gemv mxfp8 vec16: kernel or emitter unavailable")
	}
	if rows <= 0 || cols <= 0 || rows > math.MaxInt32 || cols > math.MaxInt32-255 || rows > math.MaxInt/cols {
		return fmt.Errorf("afmoe gemv mxfp8 vec16: invalid dimensions")
	}
	blocksPerRow := (cols + 31) / 32
	if weightE4M3.Len() != rows*cols || scaleE8M0.Len() != rows*blocksPerRow ||
		x.Len() != cols || out.Len() != rows ||
		weightE4M3.Ptr() == 0 || scaleE8M0.Ptr() == 0 || x.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe gemv mxfp8 vec16: invalid buffer lengths or pointers")
	}
	round := int32(0)
	if roundOutput {
		round = 1
	}
	return emit(
		cudalaunch.Kernel(k.GemvMXFP8Vec16).Grid(uint32(rows), 1, 1).Block(256, 1, 1),
		weightE4M3, scaleE8M0, x, out, int32(rows), int32(cols), round,
	)
}

// EmitMMALinearTokensBF16 launches afmoe_mma_linear_tokens_bf16 using 4 warps
// (128 threads) per CTA, where each warp computes a 16x8 output tile via
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
func (k *AfmoeTensorCoreKernels) EmitMMALinearTokensBF16(
	weight deviceWeight, x, out cudamem.Slice[float32],
	rows, cols, tokens int, roundOutput bool, emit afmoeKernelEmitter,
) error {
	if k == nil || k.MMALinearTokensBF16 == 0 || emit == nil {
		return fmt.Errorf("afmoe mma linear tokens bf16: kernel or emitter unavailable")
	}
	if rows <= 0 || cols <= 0 || tokens <= 0 || rows > math.MaxInt32 || cols > math.MaxInt32 || tokens > 65535 ||
		rows > math.MaxInt/cols || x.Len() != tokens*cols || out.Len() != tokens*rows || x.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe mma linear tokens bf16: invalid dimensions or buffers")
	}
	n := rows * cols
	if !afmoeCoreWeight(weight, n) || afmoeCoreOverlap(x.Ptr(), tokens*cols*4, out.Ptr(), tokens*rows*4) || afmoeCoreOverlap(weight.Ptr(), n*2, out.Ptr(), tokens*rows*4) {
		return fmt.Errorf("afmoe mma linear tokens bf16: invalid weight storage or overlapping output")
	}
	round := int32(0)
	if roundOutput {
		round = 1
	}
	const warpsPerBlock = 4
	const nPerBlock = warpsPerBlock * 8
	gridX := uint32((rows + nPerBlock - 1) / nPerBlock)
	gridY := uint32((tokens + 15) / 16)
	return emit(
		cudalaunch.Kernel(k.MMALinearTokensBF16).Grid(gridX, gridY, 1).Block(warpsPerBlock*32, 1, 1),
		weight, x, out, int32(rows), int32(cols), int32(tokens), round,
	)
}

// EmitGroupedMoEGateUpMMABF16 launches afmoe_grouped_moe_gate_up_mma_bf16 as a
// single persistent tile-scheduled launch across all active experts.
func (k *AfmoeTensorCoreKernels) EmitGroupedMoEGateUpMMABF16(
	x cudamem.Slice[float32], gateTable, upTable cudamem.Slice[uint64],
	expertOffsets, sortedTokenSlots cudamem.Slice[int32], activation cudamem.Slice[float32],
	hidden, intermediate, numExperts, topK int, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GroupedMoEGateUpMMABF16 == 0 || emit == nil {
		return fmt.Errorf("afmoe grouped moe gate_up mma bf16: kernel or emitter unavailable")
	}
	if hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 ||
		gateTable.Len() != numExperts || upTable.Len() != numExperts || expertOffsets.Len() < numExperts+1 ||
		x.Ptr() == 0 || gateTable.Ptr() == 0 || upTable.Ptr() == 0 || expertOffsets.Ptr() == 0 || sortedTokenSlots.Ptr() == 0 || activation.Ptr() == 0 {
		return fmt.Errorf("afmoe grouped moe gate_up mma bf16: invalid dimensions or buffers")
	}
	routes := sortedTokenSlots.Len()
	if routes <= 0 || routes%topK != 0 || x.Len() != (routes/topK)*hidden || activation.Len() != routes*intermediate {
		return fmt.Errorf("afmoe grouped moe gate_up mma bf16: mismatched token/route buffer lengths")
	}
	const persistentCTAs = 256
	const threadsPerCTA = 128
	return emit(
		cudalaunch.Kernel(k.GroupedMoEGateUpMMABF16).Grid(persistentCTAs, 1, 1).Block(threadsPerCTA, 1, 1),
		x, gateTable, upTable, expertOffsets, sortedTokenSlots, activation,
		int32(hidden), int32(intermediate), int32(numExperts), int32(topK),
	)
}

// EmitGroupedMoEDownMMABF16 launches afmoe_grouped_moe_down_mma_bf16 as a
// single persistent tile-scheduled launch across all active experts.
func (k *AfmoeTensorCoreKernels) EmitGroupedMoEDownMMABF16(
	activation cudamem.Slice[float32], downTable cudamem.Slice[uint64],
	expertOffsets, sortedTokenSlots cudamem.Slice[int32], output cudamem.Slice[float32],
	intermediate, hidden, numExperts int, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GroupedMoEDownMMABF16 == 0 || emit == nil {
		return fmt.Errorf("afmoe grouped moe down mma bf16: kernel or emitter unavailable")
	}
	if intermediate <= 0 || hidden <= 0 || numExperts <= 0 ||
		downTable.Len() != numExperts || expertOffsets.Len() < numExperts+1 ||
		activation.Ptr() == 0 || downTable.Ptr() == 0 || expertOffsets.Ptr() == 0 || sortedTokenSlots.Ptr() == 0 || output.Ptr() == 0 {
		return fmt.Errorf("afmoe grouped moe down mma bf16: invalid dimensions or buffers")
	}
	routes := sortedTokenSlots.Len()
	if routes <= 0 || activation.Len() != routes*intermediate || output.Len() != routes*hidden {
		return fmt.Errorf("afmoe grouped moe down mma bf16: mismatched route buffer lengths")
	}
	const persistentCTAs = 256
	const threadsPerCTA = 128
	return emit(
		cudalaunch.Kernel(k.GroupedMoEDownMMABF16).Grid(persistentCTAs, 1, 1).Block(threadsPerCTA, 1, 1),
		activation, downTable, expertOffsets, sortedTokenSlots, output,
		int32(intermediate), int32(hidden), int32(numExperts),
	)
}

// EmitGroupedMoEGateUpMXFP8 launches afmoe_grouped_moe_gate_up_mxfp8 as a
// single persistent tile-scheduled launch across all active MXFP8 experts.
func (k *AfmoeTensorCoreKernels) EmitGroupedMoEGateUpMXFP8(
	x cudamem.Slice[float32],
	gateE4M3Table, gateScaleTable, upE4M3Table, upScaleTable cudamem.Slice[uint64],
	expertOffsets, sortedTokenSlots cudamem.Slice[int32], activation cudamem.Slice[float32],
	hidden, intermediate, numExperts, topK int, emit afmoeKernelEmitter,
) error {
	if k == nil || k.GroupedMoEGateUpMXFP8 == 0 || emit == nil {
		return fmt.Errorf("afmoe grouped moe gate_up mxfp8: kernel or emitter unavailable")
	}
	if hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 ||
		gateE4M3Table.Len() != numExperts || gateScaleTable.Len() != numExperts ||
		upE4M3Table.Len() != numExperts || upScaleTable.Len() != numExperts ||
		expertOffsets.Len() < numExperts+1 ||
		x.Ptr() == 0 || gateE4M3Table.Ptr() == 0 || gateScaleTable.Ptr() == 0 ||
		upE4M3Table.Ptr() == 0 || upScaleTable.Ptr() == 0 ||
		expertOffsets.Ptr() == 0 || sortedTokenSlots.Ptr() == 0 || activation.Ptr() == 0 {
		return fmt.Errorf("afmoe grouped moe gate_up mxfp8: invalid dimensions or buffers")
	}
	routes := sortedTokenSlots.Len()
	if routes <= 0 || routes%topK != 0 || x.Len() != (routes/topK)*hidden || activation.Len() != routes*intermediate {
		return fmt.Errorf("afmoe grouped moe gate_up mxfp8: mismatched token/route buffer lengths")
	}
	const persistentCTAs = 256
	const threadsPerCTA = 128
	return emit(
		cudalaunch.Kernel(k.GroupedMoEGateUpMXFP8).Grid(persistentCTAs, 1, 1).Block(threadsPerCTA, 1, 1),
		x, gateE4M3Table, gateScaleTable, upE4M3Table, upScaleTable,
		expertOffsets, sortedTokenSlots, activation,
		int32(hidden), int32(intermediate), int32(numExperts), int32(topK),
	)
}

// ============================================================================
// Blackwell sm_103a (GB300) tcgen05 Instruction Descriptors & TMEM Plan
// ============================================================================

// AfmoeTCGen05Kind identifies the Blackwell tcgen05.mma instruction kind.
type AfmoeTCGen05Kind string

const (
	AfmoeTCGen05KindF16    AfmoeTCGen05Kind = "tcgen05.mma.cta_group::1.kind::f16"
	AfmoeTCGen05KindF8F6F4 AfmoeTCGen05Kind = "tcgen05.mma.cta_group::1.kind::f8f6f4"
	AfmoeTCGen05KindTF32   AfmoeTCGen05Kind = "tcgen05.mma.cta_group::1.kind::tf32"
)

// AfmoeTCGen05OpDesc describes a single sm_103a tcgen05.mma operation's
// instruction descriptor, shared-memory swizzle descriptor, and TMEM layout.
type AfmoeTCGen05OpDesc struct {
	Name           string
	Kind           AfmoeTCGen05Kind
	Instruction    string
	M, N, K        int
	GroupCount     int
	TileM          int
	TileN          int
	TileK          int
	Idesc          uint32
	SmemDescA      uint64
	SmemDescB      uint64
	TMEMAccumCol   uint32
	TMEMAccumWidth uint32
	TMEMScaleACol  uint32
	TMEMScaleBCol  uint32
	TMEMTotalCols  uint32
	Stages         int
	SharedBytes    int
}

// AfmoeTCGen05Plan holds the complete Blackwell sm_103a (GB300) tcgen05
// descriptor and TMEM allocation plan for both dense projections and grouped
// MoE GEMMs at a given token batch size.
type AfmoeTCGen05Plan struct {
	ArchTarget       string
	ModelVariant     string
	BatchM           int
	PrimaryKind      AfmoeTCGen05Kind
	RouterKind       AfmoeTCGen05Kind
	DenseOps         []AfmoeTCGen05OpDesc
	RouterOp         AfmoeTCGen05OpDesc
	GroupedMoEGateUp AfmoeTCGen05OpDesc
	GroupedMoEDown   AfmoeTCGen05OpDesc
	MaxTMEMCols      uint32
	MaxSharedBytes   int
}

// TrinityMiniAfmoeConfig returns the canonical 26B Arcee Trinity-Mini AFMoE
// configuration (BF16 weights, 32 layers, 2 dense + 30 MoE, 128 experts, top-8).
func TrinityMiniAfmoeConfig() *afmoeConfig {
	layerTypes := make([]string, 32)
	for i := range layerTypes {
		if (i+1)%4 == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "sliding_attention"
		}
	}
	return &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        2048,
			IntermediateSize:  6144,
			NumHiddenLayers:   32,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  4,
			ExplicitHeadDim:   128,
			VocabSize:         200192,
			MaxSeqLen:         131072,
			RopeTheta:         10000,
			RmsNormEps:        1e-5,
		},
		DType:                  "bfloat16",
		LayerTypes:             layerTypes,
		SlidingWindow:          2048,
		GlobalAttnEveryNLayers: 4,
		NumDenseLayers:         2,
		MoEIntermediateSize:    1024,
		NumExperts:             128,
		NumExpertsPerTok:       8,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}
}

// ExtendedMXFP8AfmoeConfig returns an MXFP8-quantized AFMoE configuration for
// sm_103a tcgen05 descriptor planning.
func ExtendedMXFP8AfmoeConfig() *afmoeConfig {
	layerTypes := make([]string, 64)
	for i := range layerTypes {
		if (i+1)%4 == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "sliding_attention"
		}
	}
	return &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        4096,
			IntermediateSize:  12288,
			NumHiddenLayers:   64,
			NumAttentionHeads: 64,
			NumKeyValueHeads:  8,
			ExplicitHeadDim:   128,
			VocabSize:         200192,
			MaxSeqLen:         131072,
			RopeTheta:         10000,
			RmsNormEps:        1e-5,
		},
		DType:                  "mxfp8",
		LayerTypes:             layerTypes,
		SlidingWindow:          2048,
		GlobalAttnEveryNLayers: 4,
		NumDenseLayers:         4,
		MoEIntermediateSize:    1536,
		NumExperts:             128,
		NumExpertsPerTok:       8,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}
}

// encodeSM103Idesc encodes the CUTLASS cute::UMMA 32-bit instruction descriptor
// for tcgen05.mma.cta_group::1:
//   - bit 4:      accumulator format (1 = FP32)
//   - bits 7..9:  A element format (1 = BF16/E4M3, 2 = TF32)
//   - bits 10..12: B element format (1 = BF16/E4M3, 2 = TF32)
//   - bits 17..22: TileN / 8
//   - bits 24..28: TileM / 16
func encodeSM103Idesc(kind AfmoeTCGen05Kind, tileM, tileN int) uint32 {
	var aFmt, bFmt uint32 = 1, 1
	if kind == AfmoeTCGen05KindTF32 {
		aFmt, bFmt = 2, 2
	}
	d := (uint32(1) << 4) | (aFmt << 7) | (bFmt << 10) | (uint32(tileN>>3) << 17) | (uint32(tileM>>4) << 24)
	return d
}

// encodeSM103SmemDescSw128 encodes the 64-bit shared-memory descriptor for a
// 1024-byte-aligned 128-byte swizzled K-major operand at shared offset saddr:
//   - bits 0..13:  (saddr >> 4) & 0x3fff
//   - bits 16..29: leading byte offset in 16B units (1)
//   - bits 32..45: stride byte offset in 16B units (64 = 1024B)
//   - bit 46:      descriptor version 1
//   - bits 61..63: layout type 2 (128-byte swizzle)
func encodeSM103SmemDescSw128(saddr uint32) uint64 {
	return uint64((saddr>>4)&0x3fff) | (uint64(1) << 16) | (uint64(64) << 32) | (uint64(1) << 46) | (uint64(2) << 61)
}

func buildSM103OpDesc(name string, kind AfmoeTCGen05Kind, m, n, k, groupCount int) (AfmoeTCGen05OpDesc, error) {
	if m <= 0 || n <= 0 || k <= 0 || groupCount <= 0 {
		return AfmoeTCGen05OpDesc{}, fmt.Errorf("sm103 tcgen05 %s: invalid dimensions m=%d n=%d k=%d groups=%d", name, m, n, k, groupCount)
	}
	const tileM = 128
	var tileN int
	if m <= 128 {
		tileN = max(16, ((m+15)/16)*16)
	} else {
		tileN = 128
	}
	var tileK int
	var insn string
	switch kind {
	case AfmoeTCGen05KindF16:
		tileK = 64
		insn = "tcgen05.mma.cta_group::1.kind::f16"
	case AfmoeTCGen05KindF8F6F4:
		tileK = 128
		insn = "tcgen05.mma.cta_group::1.kind::f8f6f4"
	case AfmoeTCGen05KindTF32:
		tileK = 32
		insn = "tcgen05.mma.cta_group::1.kind::tf32"
	default:
		return AfmoeTCGen05OpDesc{}, fmt.Errorf("sm103 tcgen05 %s: unsupported kind %q", name, kind)
	}
	if k%tileK != 0 {
		return AfmoeTCGen05OpDesc{}, fmt.Errorf("sm103 tcgen05 %s: K=%d not a multiple of tileK=%d", name, k, tileK)
	}

	accumWidth := uint32(tileN)
	neededCols := accumWidth
	var scaleACol, scaleBCol uint32
	if kind == AfmoeTCGen05KindF8F6F4 {
		scaleACol = accumWidth
		scaleBCol = accumWidth + 32
		neededCols += 64
	}
	tmemCols := uint32(32)
	for tmemCols < neededCols {
		tmemCols *= 2
	}
	if tmemCols > 512 {
		return AfmoeTCGen05OpDesc{}, fmt.Errorf("sm103 tcgen05 %s: TMEM columns %d exceed 512-column SM limit", name, tmemCols)
	}

	stageBytes := (tileM + tileN) * 128
	fixedShared := 2048
	if kind == AfmoeTCGen05KindF8F6F4 {
		stageBytes += (tileM + tileN) * 16
		fixedShared += 2 * 4096
	}
	stageBytes = (stageBytes + 1023) &^ 1023
	const smemBudget = 200 * 1024
	stages := min(8, (smemBudget-fixedShared)/stageBytes)
	if stages < 2 {
		stages = 2
	}
	sharedBytes := fixedShared + stages*stageBytes

	saddrA := uint32(fixedShared)
	saddrB := uint32(fixedShared + tileM*128)

	return AfmoeTCGen05OpDesc{
		Name:           name,
		Kind:           kind,
		Instruction:    insn,
		M:              m,
		N:              n,
		K:              k,
		GroupCount:     groupCount,
		TileM:          tileM,
		TileN:          tileN,
		TileK:          tileK,
		Idesc:          encodeSM103Idesc(kind, tileM, tileN),
		SmemDescA:      encodeSM103SmemDescSw128(saddrA),
		SmemDescB:      encodeSM103SmemDescSw128(saddrB),
		TMEMAccumCol:   0,
		TMEMAccumWidth: accumWidth,
		TMEMScaleACol:  scaleACol,
		TMEMScaleBCol:  scaleBCol,
		TMEMTotalCols:  tmemCols,
		Stages:         stages,
		SharedBytes:    sharedBytes,
	}, nil
}

// BuildAfmoeSM103TCGen05Plan constructs the Blackwell sm_103a (GB300) tcgen05
// instruction descriptors and TMEM column layout for both dense projections,
// TF32 router projection, and grouped MoE GEMMs.
func BuildAfmoeSM103TCGen05Plan(cfg *afmoeConfig, batchM int) (*AfmoeTCGen05Plan, error) {
	if cfg == nil {
		return nil, fmt.Errorf("sm103 tcgen05 plan: nil afmoeConfig")
	}
	if batchM <= 0 || batchM > 65536 {
		return nil, fmt.Errorf("sm103 tcgen05 plan: invalid batchM %d", batchM)
	}
	h := cfg.HiddenSize
	hd := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * hd
	kvDim := cfg.NumKeyValueHeads * hd
	inter := cfg.IntermediateSize
	moeInter := cfg.MoEIntermediateSize
	experts := cfg.NumExperts
	topK := cfg.NumExpertsPerTok
	if h <= 0 || hd <= 0 || qDim <= 0 || kvDim <= 0 || inter <= 0 || moeInter <= 0 || experts <= 0 || topK <= 0 {
		return nil, fmt.Errorf("sm103 tcgen05 plan: incomplete model dimensions in afmoeConfig")
	}

	primaryKind := AfmoeTCGen05KindF16
	variant := "AFMoE-BF16"
	if cfg.DType == "mxfp8" || cfg.DType == "fp8" || h >= 4096 {
		if cfg.DType == "mxfp8" || cfg.DType == "fp8" {
			primaryKind = AfmoeTCGen05KindF8F6F4
		}
		if h >= 4096 {
			variant = "AFMoE-MXFP8-SM103"
		}
	}
	routerKind := AfmoeTCGen05KindTF32

	denseSpecs := []struct {
		name string
		n, k int
	}{
		{"q_proj", qDim, h},
		{"k_proj", kvDim, h},
		{"v_proj", kvDim, h},
		{"attn_gate_proj", qDim, h},
		{"o_proj", h, qDim},
		{"dense_gate_up_proj", 2 * inter, h},
		{"dense_down_proj", h, inter},
		{"shared_gate_up_proj", 2 * moeInter, h},
		{"shared_down_proj", h, moeInter},
		{"lm_head", cfg.VocabSize, h},
	}

	plan := &AfmoeTCGen05Plan{
		ArchTarget:   "sm_103a",
		ModelVariant: variant,
		BatchM:       batchM,
		PrimaryKind:  primaryKind,
		RouterKind:   routerKind,
	}

	for _, spec := range denseSpecs {
		op, err := buildSM103OpDesc(spec.name, primaryKind, batchM, spec.n, spec.k, 1)
		if err != nil {
			return nil, err
		}
		plan.DenseOps = append(plan.DenseOps, op)
		if op.TMEMTotalCols > plan.MaxTMEMCols {
			plan.MaxTMEMCols = op.TMEMTotalCols
		}
		if op.SharedBytes > plan.MaxSharedBytes {
			plan.MaxSharedBytes = op.SharedBytes
		}
	}

	routerOp, err := buildSM103OpDesc("router_gate_tf32", routerKind, batchM, experts, h, 1)
	if err != nil {
		return nil, err
	}
	plan.RouterOp = routerOp
	if routerOp.TMEMTotalCols > plan.MaxTMEMCols {
		plan.MaxTMEMCols = routerOp.TMEMTotalCols
	}
	if routerOp.SharedBytes > plan.MaxSharedBytes {
		plan.MaxSharedBytes = routerOp.SharedBytes
	}

	routedM := max(1, (batchM*topK+experts-1)/experts)
	gateUpOp, err := buildSM103OpDesc("grouped_moe_gate_up", primaryKind, routedM, 2*moeInter, h, experts)
	if err != nil {
		return nil, err
	}
	downOp, err := buildSM103OpDesc("grouped_moe_down", primaryKind, routedM, h, moeInter, experts)
	if err != nil {
		return nil, err
	}
	plan.GroupedMoEGateUp = gateUpOp
	plan.GroupedMoEDown = downOp
	for _, op := range []AfmoeTCGen05OpDesc{gateUpOp, downOp} {
		if op.TMEMTotalCols > plan.MaxTMEMCols {
			plan.MaxTMEMCols = op.TMEMTotalCols
		}
		if op.SharedBytes > plan.MaxSharedBytes {
			plan.MaxSharedBytes = op.SharedBytes
		}
	}

	return plan, nil
}

// ============================================================================
// CPU Reference & Kernel Simulators for Numerical Parity Verification
// ============================================================================

func afmoeSwiGLU(gate, up float32) float32 {
	g := afmoeBF16(gate)
	u := afmoeBF16(up)
	silu := afmoeBF16(float32(float64(g) / (1.0 + math.Exp(-float64(g)))))
	return afmoeBF16(silu * u)
}

func decodeMXFP8E4M3(code uint8) float32 {
	sign := uint32(code>>7) << 31
	exp := uint32(code>>3) & 0x0f
	mant := uint32(code & 0x07)
	if exp == 0x0f && mant == 0x07 {
		return math.Float32frombits(0x7fc00000)
	}
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		v := float32(mant) * (1.0 / 512.0)
		if sign != 0 {
			return -v
		}
		return v
	}
	f32Exp := (exp - 7 + 127) << 23
	f32Mant := mant << 20
	return math.Float32frombits(sign | f32Exp | f32Mant)
}

func decodeMXFP8E8M0(scaleExp uint8) float32 {
	if scaleExp == 0xff {
		return math.Float32frombits(0x7fc00000)
	}
	return math.Float32frombits(uint32(scaleExp) << 23)
}

// afmoeMLPFullF32 is the scalar FP32-accumulated, BF16-rounded SwiGLU MLP
// reference across tokens rows (M=1 decode, M=8 verify, M=64 prefill).
func afmoeMLPFullF32(x, gate, up, down []float32, tokens, hidden, intermediate int) ([]float32, error) {
	if tokens <= 0 || hidden <= 0 || intermediate <= 0 {
		return nil, fmt.Errorf("afmoeMLPFullF32: invalid dimensions")
	}
	if len(x) != tokens*hidden || len(gate) != intermediate*hidden || len(up) != intermediate*hidden || len(down) != hidden*intermediate {
		return nil, fmt.Errorf("afmoeMLPFullF32: mismatched slice lengths")
	}
	out := make([]float32, tokens*hidden)
	act := make([]float32, intermediate)
	for t := range tokens {
		xRow := x[t*hidden : (t+1)*hidden]
		for r := range intermediate {
			gRow := gate[r*hidden : (r+1)*hidden]
			uRow := up[r*hidden : (r+1)*hidden]
			var gSum, uSum float32
			for c := range hidden {
				xv := afmoeBF16(xRow[c])
				gSum += afmoeBF16(gRow[c]) * xv
				uSum += afmoeBF16(uRow[c]) * xv
			}
			act[r] = afmoeSwiGLU(gSum, uSum)
		}
		outRow := out[t*hidden : (t+1)*hidden]
		for r := range hidden {
			dRow := down[r*intermediate : (r+1)*intermediate]
			var dSum float32
			for c := range intermediate {
				dSum += afmoeBF16(dRow[c]) * act[c]
			}
			outRow[r] = afmoeBF16(dSum)
		}
	}
	return out, nil
}

// afmoeMoELayerFullF32 is the scalar FP32-accumulated, BF16-rounded full MoE
// layer reference (router + sigmoid top-k + shared expert + routed experts +
// expert-ID-ordered combine) across tokens rows.
func afmoeMoELayerFullF32(
	x, router, bias, sharedGate, sharedUp, sharedDown []float32,
	expertGate, expertUp, expertDown [][]float32,
	tokens, hidden, intermediate, topK int,
	normalize bool, eps, scale float32, wide bool,
) ([]float32, error) {
	numExperts := len(expertGate)
	if tokens <= 0 || hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 || topK > numExperts {
		return nil, fmt.Errorf("afmoeMoELayerFullF32: invalid dimensions")
	}
	if len(x) != tokens*hidden || len(router) != numExperts*hidden ||
		(bias != nil && len(bias) != numExperts) ||
		len(expertUp) != numExperts || len(expertDown) != numExperts {
		return nil, fmt.Errorf("afmoeMoELayerFullF32: mismatched slice lengths")
	}
	sharedOutAll, err := afmoeMLPFullF32(x, sharedGate, sharedUp, sharedDown, tokens, hidden, intermediate)
	if err != nil {
		return nil, fmt.Errorf("afmoeMoELayerFullF32 shared: %w", err)
	}
	out := make([]float32, tokens*hidden)
	for t := range tokens {
		xRow := x[t*hidden : (t+1)*hidden]
		logits := make([]float32, numExperts)
		for e := range numExperts {
			rRow := router[e*hidden : (e+1)*hidden]
			var sum float32
			for c := range hidden {
				sum += afmoeBF16(rRow[c]) * afmoeBF16(xRow[c])
			}
			logits[e] = afmoeBF16(sum)
		}
		ids, weights, err := afmoeRoute(logits, bias, topK, normalize, eps, scale)
		if err != nil {
			return nil, err
		}
		expertOuts := make([][]float32, topK)
		for k, expertID := range ids {
			eo, err := afmoeMLPFullF32(xRow, expertGate[expertID], expertUp[expertID], expertDown[expertID], 1, hidden, intermediate)
			if err != nil {
				return nil, err
			}
			expertOuts[k] = eo
		}
		weighted, err := afmoeWeightedExperts(expertOuts, weights)
		if err != nil {
			return nil, err
		}
		combined, err := afmoeCombineExperts(sharedOutAll[t*hidden:(t+1)*hidden], weighted, ids, wide)
		if err != nil {
			return nil, err
		}
		copy(out[t*hidden:(t+1)*hidden], combined)
	}
	return out, nil
}

// SimulateVec8GemvBF16 simulates afmoe_gemv_bf16_vec8 (uint4 8xBF16 loads per
// thread, warp-level shuffle reduction + shared-memory warp reduction).
func SimulateVec8GemvBF16(weight, x []float32, rows, cols int, roundOutput bool) ([]float32, error) {
	if rows <= 0 || cols <= 0 || len(weight) != rows*cols || len(x) != cols {
		return nil, fmt.Errorf("SimulateVec8GemvBF16: invalid dimensions")
	}
	const blockThreads = 128
	out := make([]float32, rows)
	vecCols := cols &^ 7
	numVec := vecCols >> 3
	for r := range rows {
		wRow := weight[r*cols : (r+1)*cols]
		var partials [blockThreads]float32
		for tid := range blockThreads {
			var sum float32
			for v := tid; v < numVec; v += blockThreads {
				base := v << 3
				for j := range 8 {
					sum += afmoeBF16(wRow[base+j]) * afmoeBF16(x[base+j])
				}
			}
			for col := vecCols + tid; col < cols; col += blockThreads {
				sum += afmoeBF16(wRow[col]) * afmoeBF16(x[col])
			}
			partials[tid] = sum
		}
		var warpSums [blockThreads / 32]float32
		for w := range blockThreads / 32 {
			var ws float32
			for lane := range 32 {
				ws += partials[w*32+lane]
			}
			warpSums[w] = ws
		}
		var total float32
		for _, ws := range warpSums {
			total += ws
		}
		if roundOutput {
			total = afmoeBF16(total)
		}
		out[r] = total
	}
	return out, nil
}

// SimulateVec8FusedGateUp simulates afmoe_gemv_gate_up_bf16_vec8 (1-row/CTA
// fused gate_proj + up_proj + SwiGLU with uint4 8xBF16 loads) followed by
// afmoe_gemv_bf16_vec8 down_proj.
func SimulateVec8FusedGateUp(x, gate, up, down []float32, hidden, intermediate int) (act, out []float32, err error) {
	if hidden <= 0 || intermediate <= 0 ||
		len(x) != hidden || len(gate) != intermediate*hidden || len(up) != intermediate*hidden || len(down) != hidden*intermediate {
		return nil, nil, fmt.Errorf("SimulateVec8FusedGateUp: invalid dimensions")
	}
	const blockThreads = 128
	act = make([]float32, intermediate)
	vecCols := hidden &^ 7
	numVec := vecCols >> 3
	for r := range intermediate {
		gRow := gate[r*hidden : (r+1)*hidden]
		uRow := up[r*hidden : (r+1)*hidden]
		var gPartials, uPartials [blockThreads]float32
		for tid := range blockThreads {
			var gSum, uSum float32
			for v := tid; v < numVec; v += blockThreads {
				base := v << 3
				for j := range 8 {
					xv := afmoeBF16(x[base+j])
					gSum += afmoeBF16(gRow[base+j]) * xv
					uSum += afmoeBF16(uRow[base+j]) * xv
				}
			}
			for col := vecCols + tid; col < hidden; col += blockThreads {
				xv := afmoeBF16(x[col])
				gSum += afmoeBF16(gRow[col]) * xv
				uSum += afmoeBF16(uRow[col]) * xv
			}
			gPartials[tid] = gSum
			uPartials[tid] = uSum
		}
		var gTotal, uTotal float32
		for tid := range blockThreads {
			gTotal += gPartials[tid]
			uTotal += uPartials[tid]
		}
		act[r] = afmoeSwiGLU(gTotal, uTotal)
	}
	out, err = SimulateVec8GemvBF16(down, act, hidden, intermediate, true)
	if err != nil {
		return nil, nil, err
	}
	return act, out, nil
}

// SimulateVec16GemvMXFP8 simulates afmoe_gemv_mxfp8_vec16 (16x E4M3 weights per
// uint4 load with E8M0 per-32 block scales).
func SimulateVec16GemvMXFP8(weightE4M3, scaleE8M0 []uint8, x []float32, rows, cols int, roundOutput bool) ([]float32, error) {
	blocksPerRow := (cols + 31) >> 5
	if rows <= 0 || cols <= 0 || len(weightE4M3) != rows*cols || len(scaleE8M0) != rows*blocksPerRow || len(x) != cols {
		return nil, fmt.Errorf("SimulateVec16GemvMXFP8: invalid dimensions")
	}
	out := make([]float32, rows)
	for r := range rows {
		wRow := weightE4M3[r*cols : (r+1)*cols]
		sRow := scaleE8M0[r*blocksPerRow : (r+1)*blocksPerRow]
		var sum float32
		for col := range cols {
			scale := decodeMXFP8E8M0(sRow[col>>5])
			w := decodeMXFP8E4M3(wRow[col]) * scale
			sum += w * x[col]
		}
		if roundOutput {
			sum = afmoeBF16(sum)
		}
		out[r] = sum
	}
	return out, nil
}

// SimulateMMALinearTokensBF16 simulates afmoe_mma_linear_tokens_bf16 using the
// exact m16n8k16.row.col.f32.bf16.bf16.f32 tile decomposition.
func SimulateMMALinearTokensBF16(weight, x []float32, rows, cols, tokens int, roundOutput bool) ([]float32, error) {
	if rows <= 0 || cols <= 0 || tokens <= 0 || len(weight) != rows*cols || len(x) != tokens*cols {
		return nil, fmt.Errorf("SimulateMMALinearTokensBF16: invalid dimensions")
	}
	out := make([]float32, tokens*rows)
	for mBase := 0; mBase < tokens; mBase += 16 {
		for nBase := 0; nBase < rows; nBase += 8 {
			var acc [16][8]float32
			for kBase := 0; kBase < cols; kBase += 16 {
				for lane := range 32 {
					groupID := lane >> 2
					tidInGroup := lane & 3
					m0 := groupID
					m1 := groupID + 8
					n0 := tidInGroup << 1
					n1 := n0 + 1
					for k := range 16 {
						gk := kBase + k
						if gk >= cols {
							continue
						}
						var am0, am1, bn0, bn1 float32
						if mBase+m0 < tokens {
							am0 = afmoeBF16(x[(mBase+m0)*cols+gk])
						}
						if mBase+m1 < tokens {
							am1 = afmoeBF16(x[(mBase+m1)*cols+gk])
						}
						if nBase+n0 < rows {
							bn0 = afmoeBF16(weight[(nBase+n0)*cols+gk])
						}
						if nBase+n1 < rows {
							bn1 = afmoeBF16(weight[(nBase+n1)*cols+gk])
						}
						acc[m0][n0] += am0 * bn0
						acc[m0][n1] += am0 * bn1
						acc[m1][n0] += am1 * bn0
						acc[m1][n1] += am1 * bn1
					}
				}
			}
			for mI := range 16 {
				gm := mBase + mI
				if gm >= tokens {
					continue
				}
				for nI := range 8 {
					gn := nBase + nI
					if gn >= rows {
						continue
					}
					v := acc[mI][nI]
					if roundOutput {
						v = afmoeBF16(v)
					}
					out[gm*rows+gn] = v
				}
			}
		}
	}
	return out, nil
}

// GroupedMoESimStats records tile scheduling metrics from SimulateGroupedMoEGateUpDown.
type GroupedMoESimStats struct {
	Tokens          int
	TotalRoutes     int
	ActiveExperts   int
	SkippedExperts  int
	GateUpMMATiles  int
	DownMMATiles    int
	ExpertOffsets   []int32
	SortedRouteSlot []int32
}

// SimulateGroupedMoEGateUpDown simulates the full batched MoE layer using
// compact route bucketing and persistent tile-scheduled Grouped MoE GEMM
// (afmoe_grouped_moe_gate_up_mma_bf16 + afmoe_grouped_moe_down_mma_bf16) across
// all active experts in a single pass.
func SimulateGroupedMoEGateUpDown(
	x, router, bias, sharedGate, sharedUp, sharedDown []float32,
	expertGate, expertUp, expertDown [][]float32,
	tokens, hidden, intermediate, topK int,
	normalize bool, eps, scale float32, wide bool,
) ([]float32, GroupedMoESimStats, error) {
	numExperts := len(expertGate)
	if tokens <= 0 || hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 || topK > numExperts {
		return nil, GroupedMoESimStats{}, fmt.Errorf("SimulateGroupedMoEGateUpDown: invalid dimensions")
	}
	routes := tokens * topK

	// 1. Router projection via m16n8k16 MMA (or vec8 GEMV for M=1) + routing.
	logitsAll, err := SimulateMMALinearTokensBF16(router, x, numExperts, hidden, tokens, true)
	if err != nil {
		return nil, GroupedMoESimStats{}, err
	}
	idsAll := make([]int, routes)
	weightsAll := make([]float32, routes)
	for t := range tokens {
		ids, weights, err := afmoeRoute(logitsAll[t*numExperts:(t+1)*numExperts], bias, topK, normalize, eps, scale)
		if err != nil {
			return nil, GroupedMoESimStats{}, err
		}
		copy(idsAll[t*topK:(t+1)*topK], ids)
		copy(weightsAll[t*topK:(t+1)*topK], weights)
	}

	// 2. Compact expert bucketing (matches AFMoEBucketRoutes).
	expertOffsets := make([]int32, numExperts+1)
	sortedSlots := make([]int32, routes)
	cursor := int32(0)
	activeExperts := 0
	for e := range numExperts {
		expertOffsets[e] = cursor
		for r := range routes {
			if idsAll[r] == e {
				sortedSlots[cursor] = int32(r)
				cursor++
			}
		}
		if cursor > expertOffsets[e] {
			activeExperts++
		}
	}
	expertOffsets[numExperts] = cursor

	// 3. Shared expert projection via m16n8k16 MMA.
	sharedGateOut, err := SimulateMMALinearTokensBF16(sharedGate, x, intermediate, hidden, tokens, true)
	if err != nil {
		return nil, GroupedMoESimStats{}, err
	}
	sharedUpOut, err := SimulateMMALinearTokensBF16(sharedUp, x, intermediate, hidden, tokens, true)
	if err != nil {
		return nil, GroupedMoESimStats{}, err
	}
	sharedAct := make([]float32, tokens*intermediate)
	for i := range sharedAct {
		sharedAct[i] = afmoeSwiGLU(sharedGateOut[i], sharedUpOut[i])
	}
	sharedOut, err := SimulateMMALinearTokensBF16(sharedDown, sharedAct, hidden, intermediate, tokens, true)
	if err != nil {
		return nil, GroupedMoESimStats{}, err
	}

	// 4. Persistent tile-scheduled Grouped MoE Gate+Up+SwiGLU MMA.
	routedAct := make([]float32, routes*intermediate)
	nTilesGateUp := (intermediate + 7) / 8
	gateUpTiles := 0
	for e := range numExperts {
		begin := int(expertOffsets[e])
		end := int(expertOffsets[e+1])
		count := end - begin
		if count <= 0 {
			continue
		}
		mTiles := (count + 15) / 16
		gateUpTiles += mTiles * nTilesGateUp
		gW := expertGate[e]
		uW := expertUp[e]
		for mTile := range mTiles {
			mStart := begin + mTile*16
			for nTile := range nTilesGateUp {
				nBase := nTile * 8
				var gAcc, uAcc [16][8]float32
				for kBase := 0; kBase < hidden; kBase += 16 {
					for mI := range 16 {
						rPos := mStart + mI
						if rPos >= end {
							continue
						}
						tok := int(sortedSlots[rPos]) / topK
						for nI := range 8 {
							gn := nBase + nI
							if gn >= intermediate {
								continue
							}
							for kI := range 16 {
								gk := kBase + kI
								if gk >= hidden {
									continue
								}
								xv := afmoeBF16(x[tok*hidden+gk])
								gAcc[mI][nI] += xv * afmoeBF16(gW[gn*hidden+gk])
								uAcc[mI][nI] += xv * afmoeBF16(uW[gn*hidden+gk])
							}
						}
					}
				}
				for mI := range 16 {
					rPos := mStart + mI
					if rPos >= end {
						continue
					}
					route := int(sortedSlots[rPos])
					for nI := range 8 {
						gn := nBase + nI
						if gn >= intermediate {
							continue
						}
						routedAct[route*intermediate+gn] = afmoeSwiGLU(gAcc[mI][nI], uAcc[mI][nI])
					}
				}
			}
		}
	}

	// 5. Persistent tile-scheduled Grouped MoE Down MMA.
	routedOut := make([]float32, routes*hidden)
	nTilesDown := (hidden + 7) / 8
	downTiles := 0
	for e := range numExperts {
		begin := int(expertOffsets[e])
		end := int(expertOffsets[e+1])
		count := end - begin
		if count <= 0 {
			continue
		}
		mTiles := (count + 15) / 16
		downTiles += mTiles * nTilesDown
		dW := expertDown[e]
		for mTile := range mTiles {
			mStart := begin + mTile*16
			for nTile := range nTilesDown {
				nBase := nTile * 8
				var dAcc [16][8]float32
				for kBase := 0; kBase < intermediate; kBase += 16 {
					for mI := range 16 {
						rPos := mStart + mI
						if rPos >= end {
							continue
						}
						route := int(sortedSlots[rPos])
						for nI := range 8 {
							gn := nBase + nI
							if gn >= hidden {
								continue
							}
							for kI := range 16 {
								gk := kBase + kI
								if gk >= intermediate {
									continue
								}
								av := afmoeBF16(routedAct[route*intermediate+gk])
								dAcc[mI][nI] += av * afmoeBF16(dW[gn*intermediate+gk])
							}
						}
					}
				}
				for mI := range 16 {
					rPos := mStart + mI
					if rPos >= end {
						continue
					}
					route := int(sortedSlots[rPos])
					for nI := range 8 {
						gn := nBase + nI
						if gn >= hidden {
							continue
						}
						routedOut[route*hidden+gn] = afmoeBF16(dAcc[mI][nI])
					}
				}
			}
		}
	}

	// 6. Combine shared + weighted routed expert outputs per token.
	out := make([]float32, tokens*hidden)
	for t := range tokens {
		tokRoutes := make([][]float32, topK)
		for k := range topK {
			r := t*topK + k
			tokRoutes[k] = routedOut[r*hidden : (r+1)*hidden]
		}
		weighted, err := afmoeWeightedExperts(tokRoutes, weightsAll[t*topK:(t+1)*topK])
		if err != nil {
			return nil, GroupedMoESimStats{}, err
		}
		combined, err := afmoeCombineExperts(sharedOut[t*hidden:(t+1)*hidden], weighted, idsAll[t*topK:(t+1)*topK], wide)
		if err != nil {
			return nil, GroupedMoESimStats{}, err
		}
		copy(out[t*hidden:(t+1)*hidden], combined)
	}

	stats := GroupedMoESimStats{
		Tokens:          tokens,
		TotalRoutes:     routes,
		ActiveExperts:   activeExperts,
		SkippedExperts:  numExperts - activeExperts,
		GateUpMMATiles:  gateUpTiles,
		DownMMATiles:    downTiles,
		ExpertOffsets:   expertOffsets,
		SortedRouteSlot: sortedSlots,
	}
	return out, stats, nil
}
