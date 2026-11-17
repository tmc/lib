package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

//go:embed moe_ops.cu
var embeddedMoEOpsKernelsCU string

// MoEOpsKernelsCUSource returns the embedded model-agnostic CUDA C++ source
// containing Tensor Core prefill, MoE routing/bucketing/combine, and fused
// CUDA-Graph-capturable decode kernels.
func MoEOpsKernelsCUSource() string {
	return embeddedMoEOpsKernelsCU
}

// MoEOpsKernelNames returns the exported CUDA C++ kernel entrypoint names in moe_ops.cu.
func MoEOpsKernelNames() []string {
	return []string{
		"mk_tile_linear_bf16",
		"mk_tile_gate_up_bf16",
		"mk_tile_routed_gate_up_bf16",
		"mk_tile_routed_down_bf16",
		"mk_mma_linear64_bf16",
		"mk_mma_linear128_bf16",
		"mk_mma_linear4_bf16",
		"mk_mma_gate_up_bf16",
		"mk_mma_routed_gate_up_bf16",
		"mk_mma_routed_down_bf16",
		"mk_attention_prefill_tc_bf16",
		"mk_moe_dot_bf16",
		"mk_moe_dot2_bf16",
		"mk_moe_route_tokens",
		"mk_moe_bucket_routes",
		"mk_moe_combine_tokens",
		"mk_embed_norm_at_bf16",
		"mk_add_norm_bf16",
		"mk_qkvg_at_bf16",
		"mk_qk_norm_rope_at_bf16",
		"mk_qk_norm_rope_tokens_bf16",
		"mk_attention_scores_at_bf16",
		"mk_attention_output_at_bf16",
		"mk_paged_kv_append_bf16",
		"mk_paged_attention_scores_bf16",
		"mk_paged_attention_output_bf16",
		"mk_kv_copy_bw_bf16",
		"mk_paged_flash_decode_split_kv_bf16",
		"mk_paged_flash_decode_reduce_bf16",
		"mk_batched_embed_norm_bf16",
		"mk_batched_add_norm_bf16",
		"mk_batched_qk_norm_rope_bf16",
		"mk_batched_argmax_bf16",
		"mk_argmax_stage1_bf16",
		"mk_argmax_stage2_f32",
	}
}

// MoEOpsKernelTable holds resolved driver.Function handles for all entrypoints in moe_ops.cu.
type MoEOpsKernelTable struct {
	TileLinear       driver.Function
	TileGateUp       driver.Function
	TileRoutedGateUp driver.Function
	TileRoutedDown   driver.Function

	MMALinear64     driver.Function
	MMALinear128    driver.Function
	MMALinear4      driver.Function
	MMAGateUp       driver.Function
	MMARoutedGateUp driver.Function
	MMARoutedDown   driver.Function

	AttentionPrefillTC driver.Function

	MoEDot           driver.Function
	MoEDot2          driver.Function
	MoERouteTokens   driver.Function
	MoEBucketRoutes  driver.Function
	MoECombineTokens driver.Function

	EmbedNormAt             driver.Function
	AddNorm                 driver.Function
	QKVGateAt               driver.Function
	QKNormRoPEAt            driver.Function
	QKNormRoPETokens        driver.Function
	AttentionScoresAt       driver.Function
	AttentionOutputAt       driver.Function
	PagedKVAppend           driver.Function
	PagedAttentionScores    driver.Function
	PagedAttentionOutput    driver.Function
	KVCopyBW                driver.Function
	PagedFlashDecodeSplitKV driver.Function
	PagedFlashDecodeReduce  driver.Function
	BatchedEmbedNorm        driver.Function
	BatchedAddNorm          driver.Function
	BatchedQKNormRoPE       driver.Function
	BatchedArgmax           driver.Function
	ArgmaxStage1            driver.Function
	ArgmaxStage2            driver.Function
}

// ResolveMoEOpsKernelTable resolves all kernel functions in moe_ops.cu from a loaded driver.Module.
func ResolveMoEOpsKernelTable(mod driver.Module) (*MoEOpsKernelTable, error) {
	t := &MoEOpsKernelTable{}
	resolve := func(name string, dst *driver.Function) error {
		fn, err := mod.Function(name)
		if err != nil {
			return fmt.Errorf("moe ops kernel table: resolve %s: %w", name, err)
		}
		*dst = fn
		return nil
	}
	steps := []struct {
		name string
		dst  *driver.Function
	}{
		{"mk_tile_linear_bf16", &t.TileLinear},
		{"mk_tile_gate_up_bf16", &t.TileGateUp},
		{"mk_tile_routed_gate_up_bf16", &t.TileRoutedGateUp},
		{"mk_tile_routed_down_bf16", &t.TileRoutedDown},
		{"mk_mma_linear64_bf16", &t.MMALinear64},
		{"mk_mma_linear128_bf16", &t.MMALinear128},
		{"mk_mma_linear4_bf16", &t.MMALinear4},
		{"mk_mma_gate_up_bf16", &t.MMAGateUp},
		{"mk_mma_routed_gate_up_bf16", &t.MMARoutedGateUp},
		{"mk_mma_routed_down_bf16", &t.MMARoutedDown},
		{"mk_attention_prefill_tc_bf16", &t.AttentionPrefillTC},
		{"mk_moe_dot_bf16", &t.MoEDot},
		{"mk_moe_dot2_bf16", &t.MoEDot2},
		{"mk_moe_route_tokens", &t.MoERouteTokens},
		{"mk_moe_bucket_routes", &t.MoEBucketRoutes},
		{"mk_moe_combine_tokens", &t.MoECombineTokens},
		{"mk_embed_norm_at_bf16", &t.EmbedNormAt},
		{"mk_add_norm_bf16", &t.AddNorm},
		{"mk_qkvg_at_bf16", &t.QKVGateAt},
		{"mk_qk_norm_rope_at_bf16", &t.QKNormRoPEAt},
		{"mk_qk_norm_rope_tokens_bf16", &t.QKNormRoPETokens},
		{"mk_attention_scores_at_bf16", &t.AttentionScoresAt},
		{"mk_attention_output_at_bf16", &t.AttentionOutputAt},
		{"mk_paged_kv_append_bf16", &t.PagedKVAppend},
		{"mk_paged_attention_scores_bf16", &t.PagedAttentionScores},
		{"mk_paged_attention_output_bf16", &t.PagedAttentionOutput},
		{"mk_kv_copy_bw_bf16", &t.KVCopyBW},
		{"mk_paged_flash_decode_split_kv_bf16", &t.PagedFlashDecodeSplitKV},
		{"mk_paged_flash_decode_reduce_bf16", &t.PagedFlashDecodeReduce},
		{"mk_batched_embed_norm_bf16", &t.BatchedEmbedNorm},
		{"mk_batched_add_norm_bf16", &t.BatchedAddNorm},
		{"mk_batched_qk_norm_rope_bf16", &t.BatchedQKNormRoPE},
		{"mk_batched_argmax_bf16", &t.BatchedArgmax},
		{"mk_argmax_stage1_bf16", &t.ArgmaxStage1},
		{"mk_argmax_stage2_f32", &t.ArgmaxStage2},
	}
	for _, s := range steps {
		if err := resolve(s.name, s.dst); err != nil {
			return nil, err
		}
	}
	return t, nil
}

// LaunchTileLinearBF16 launches mk_tile_linear_bf16.
func LaunchTileLinearBF16(
	fn driver.Function,
	stream driver.Stream,
	x, weight, out driver.DevicePtr,
	numTokens, inFeatures, outFeatures int,
) error {
	if numTokens <= 0 || inFeatures <= 0 || outFeatures <= 0 {
		return errors.New("mk_tile_linear_bf16: dimensions must be > 0")
	}
	xPtr := x
	wPtr := weight
	outPtr := out
	nTok := int32(numTokens)
	inDim := int32(inFeatures)
	outDim := int32(outFeatures)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&inDim),
		unsafe.Pointer(&outDim),
	}
	gridX := uint32((outFeatures + 63) / 64)
	gridY := uint32((numTokens + 63) / 64)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMMALinearBF16 launches mk_mma_linear128_bf16 when numTokens >= 128 and
// mk_mma_linear64_bf16 otherwise.
func LaunchMMALinearBF16(
	fn64, fn128 driver.Function,
	stream driver.Stream,
	x, weight, out driver.DevicePtr,
	numTokens, inFeatures, outFeatures int,
) error {
	if numTokens <= 0 || inFeatures <= 0 || outFeatures <= 0 {
		return errors.New("mk_mma_linear_bf16: dimensions must be > 0")
	}
	xPtr := x
	wPtr := weight
	outPtr := out
	nTok := int32(numTokens)
	inDim := int32(inFeatures)
	outDim := int32(outFeatures)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&inDim),
		unsafe.Pointer(&outDim),
	}
	gridX := uint32((outFeatures + 63) / 64)
	if numTokens >= 128 && fn128 != 0 {
		gridY := uint32((numTokens + 127) / 128)
		return fn128.LaunchKernel(
			driver.Dim3{X: gridX, Y: gridY, Z: 1},
			driver.Dim3{X: 256, Y: 1, Z: 1},
			0, stream, args,
		)
	}
	gridY := uint32((numTokens + 63) / 64)
	return fn64.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMMALinear4BF16 launches mk_mma_linear4_bf16 (fused 4-way projection).
func LaunchMMALinear4BF16(
	fn driver.Function,
	stream driver.Stream,
	x driver.DevicePtr,
	w0, out0 driver.DevicePtr, outDim0 int,
	w1, out1 driver.DevicePtr, outDim1 int,
	w2, out2 driver.DevicePtr, outDim2 int,
	w3, out3 driver.DevicePtr, outDim3 int,
	numTokens, inFeatures int,
) error {
	if numTokens <= 0 || inFeatures <= 0 {
		return errors.New("mk_mma_linear4_bf16: dimensions must be > 0")
	}
	xPtr := x
	w0Ptr, o0Ptr, d0 := w0, out0, int32(outDim0)
	w1Ptr, o1Ptr, d1 := w1, out1, int32(outDim1)
	w2Ptr, o2Ptr, d2 := w2, out2, int32(outDim2)
	w3Ptr, o3Ptr, d3 := w3, out3, int32(outDim3)
	nTok := int32(numTokens)
	inDim := int32(inFeatures)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&w0Ptr), unsafe.Pointer(&o0Ptr), unsafe.Pointer(&d0),
		unsafe.Pointer(&w1Ptr), unsafe.Pointer(&o1Ptr), unsafe.Pointer(&d1),
		unsafe.Pointer(&w2Ptr), unsafe.Pointer(&o2Ptr), unsafe.Pointer(&d2),
		unsafe.Pointer(&w3Ptr), unsafe.Pointer(&o3Ptr), unsafe.Pointer(&d3),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&inDim),
	}
	t0 := (outDim0 + 63) / 64
	t1 := (outDim1 + 63) / 64
	t2 := (outDim2 + 63) / 64
	t3 := (outDim3 + 63) / 64
	gridX := uint32(t0 + t1 + t2 + t3)
	gridY := uint32((numTokens + 63) / 64)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMMAGateUpBF16 launches mk_mma_gate_up_bf16.
func LaunchMMAGateUpBF16(
	fn driver.Function,
	stream driver.Stream,
	x, gateW, upW, out driver.DevicePtr,
	numTokens, hiddenSize, intermediateSize, actKind int,
) error {
	if numTokens <= 0 || hiddenSize <= 0 || intermediateSize <= 0 {
		return errors.New("mk_mma_gate_up_bf16: dimensions must be > 0")
	}
	xPtr := x
	gPtr := gateW
	uPtr := upW
	outPtr := out
	nTok := int32(numTokens)
	hDim := int32(hiddenSize)
	iDim := int32(intermediateSize)
	act := int32(actKind)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&uPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&iDim),
		unsafe.Pointer(&act),
	}
	gridX := uint32((intermediateSize + 63) / 64)
	gridY := uint32((numTokens + 63) / 64)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMMARoutedGateUpBF16 launches mk_mma_routed_gate_up_bf16.
func LaunchMMARoutedGateUpBF16(
	fn driver.Function,
	stream driver.Stream,
	x, gateWAll, upWAll, expertOffsets, sortedTokens, sortedSlots, interOut driver.DevicePtr,
	numTokens, topK, numExperts, hiddenSize, moeIntermediateSize, actKind int,
) error {
	if numTokens <= 0 || topK <= 0 || numExperts <= 0 || hiddenSize <= 0 || moeIntermediateSize <= 0 {
		return errors.New("mk_mma_routed_gate_up_bf16: dimensions must be > 0")
	}
	xPtr := x
	gPtr := gateWAll
	uPtr := upWAll
	offPtr := expertOffsets
	tokPtr := sortedTokens
	slotPtr := sortedSlots
	outPtr := interOut
	hDim := int32(hiddenSize)
	mDim := int32(moeIntermediateSize)
	act := int32(actKind)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&uPtr),
		unsafe.Pointer(&offPtr),
		unsafe.Pointer(&tokPtr),
		unsafe.Pointer(&slotPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&mDim),
		unsafe.Pointer(&act),
	}
	gridX := uint32((moeIntermediateSize + 63) / 64)
	gridY := uint32((numTokens + 63) / 64)
	gridZ := uint32(numExperts)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: gridZ},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMMARoutedDownBF16 launches mk_mma_routed_down_bf16.
func LaunchMMARoutedDownBF16(
	fn driver.Function,
	stream driver.Stream,
	interIn, downWAll, expertOffsets, sortedSlots, routedOut driver.DevicePtr,
	numTokens, topK, numExperts, moeIntermediateSize, hiddenSize int,
) error {
	if numTokens <= 0 || topK <= 0 || numExperts <= 0 || moeIntermediateSize <= 0 || hiddenSize <= 0 {
		return errors.New("mk_mma_routed_down_bf16: dimensions must be > 0")
	}
	inPtr := interIn
	dPtr := downWAll
	offPtr := expertOffsets
	slotPtr := sortedSlots
	outPtr := routedOut
	mDim := int32(moeIntermediateSize)
	hDim := int32(hiddenSize)
	args := []unsafe.Pointer{
		unsafe.Pointer(&inPtr),
		unsafe.Pointer(&dPtr),
		unsafe.Pointer(&offPtr),
		unsafe.Pointer(&slotPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&mDim),
		unsafe.Pointer(&hDim),
	}
	gridX := uint32((hiddenSize + 63) / 64)
	gridY := uint32((numTokens + 63) / 64)
	gridZ := uint32(numExperts)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: gridZ},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchAttentionPrefillTCBF16 launches mk_attention_prefill_tc_bf16.
func LaunchAttentionPrefillTCBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kCache, vCache, gate, out driver.DevicePtr,
	numTokens, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) error {
	if numTokens <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_attention_prefill_tc_bf16: dimensions must be > 0")
	}
	qPtr := q
	kPtr := kCache
	vPtr := vCache
	gPtr := gate
	outPtr := out
	nTok := int32(numTokens)
	qH := int32(numQHeads)
	kvH := int32(numKVHeads)
	hDim := int32(headDim)
	sw := int32(slidingWindow)
	sc := scale
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kPtr),
		unsafe.Pointer(&vPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&qH),
		unsafe.Pointer(&kvH),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&sw),
		unsafe.Pointer(&sc),
	}
	gridX := uint32(numQHeads)
	gridY := uint32((numTokens + 63) / 64)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMoEDotBF16 launches mk_moe_dot_bf16.
func LaunchMoEDotBF16(
	fn driver.Function,
	stream driver.Stream,
	w, x, out driver.DevicePtr,
	rows, cols int,
	fault driver.DevicePtr,
) error {
	if rows <= 0 || cols <= 0 {
		return errors.New("mk_moe_dot_bf16: rows and cols must be > 0")
	}
	wPtr := w
	xPtr := x
	outPtr := out
	r := int32(rows)
	c := int32(cols)
	fPtr := fault
	args := []unsafe.Pointer{
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&r),
		unsafe.Pointer(&c),
		unsafe.Pointer(&fPtr),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(rows), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMoEDot2BF16 launches mk_moe_dot2_bf16 (single-pass dual GEMV).
func LaunchMoEDot2BF16(
	fn driver.Function,
	stream driver.Stream,
	w0, w1, x, out0, out1 driver.DevicePtr,
	rows, cols int,
	fault driver.DevicePtr,
) error {
	if rows <= 0 || cols <= 0 {
		return errors.New("mk_moe_dot2_bf16: rows and cols must be > 0")
	}
	w0Ptr := w0
	w1Ptr := w1
	xPtr := x
	o0Ptr := out0
	o1Ptr := out1
	r := int32(rows)
	c := int32(cols)
	fPtr := fault
	args := []unsafe.Pointer{
		unsafe.Pointer(&w0Ptr),
		unsafe.Pointer(&w1Ptr),
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&o0Ptr),
		unsafe.Pointer(&o1Ptr),
		unsafe.Pointer(&r),
		unsafe.Pointer(&c),
		unsafe.Pointer(&fPtr),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(rows), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMoERouteTokens launches mk_moe_route_tokens.
func LaunchMoERouteTokens(
	fn driver.Function,
	stream driver.Stream,
	logits, expertBias, invRMS, topIndices, topWeights driver.DevicePtr,
	numTokens, numExperts, topK, scoreFunc int,
	routeNorm bool,
	routeScale float32,
	fault driver.DevicePtr,
) error {
	if numTokens <= 0 || numExperts <= 0 || topK <= 0 || topK > numExperts {
		return errors.New("mk_moe_route_tokens: invalid routing dimensions")
	}
	lPtr := logits
	bPtr := expertBias
	rmsPtr := invRMS
	idxPtr := topIndices
	wPtr := topWeights
	nExp := int32(numExperts)
	k := int32(topK)
	sf := int32(scoreFunc)
	rn := int32(0)
	if routeNorm {
		rn = 1
	}
	sc := routeScale
	fPtr := fault
	args := []unsafe.Pointer{
		unsafe.Pointer(&lPtr),
		unsafe.Pointer(&bPtr),
		unsafe.Pointer(&rmsPtr),
		unsafe.Pointer(&idxPtr),
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&nExp),
		unsafe.Pointer(&k),
		unsafe.Pointer(&sf),
		unsafe.Pointer(&rn),
		unsafe.Pointer(&sc),
		unsafe.Pointer(&fPtr),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numTokens), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMoEBucketRoutes launches mk_moe_bucket_routes.
func LaunchMoEBucketRoutes(
	fn driver.Function,
	stream driver.Stream,
	topIndices, expertOffsets, sortedTokens, sortedSlots driver.DevicePtr,
	numTokens, topK, numExperts int,
) error {
	if numTokens <= 0 || topK <= 0 || numExperts <= 0 || numExperts > 256 {
		return errors.New("mk_moe_bucket_routes: invalid bucketing dimensions")
	}
	idxPtr := topIndices
	offPtr := expertOffsets
	tokPtr := sortedTokens
	slotPtr := sortedSlots
	nTok := int32(numTokens)
	k := int32(topK)
	nExp := int32(numExperts)
	args := []unsafe.Pointer{
		unsafe.Pointer(&idxPtr),
		unsafe.Pointer(&offPtr),
		unsafe.Pointer(&tokPtr),
		unsafe.Pointer(&slotPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&k),
		unsafe.Pointer(&nExp),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchMoECombineTokens launches mk_moe_combine_tokens.
func LaunchMoECombineTokens(
	fn driver.Function,
	stream driver.Stream,
	expertOutputs, sharedOutput, routingWeights, routedExperts, combinedOut driver.DevicePtr,
	numTokens, topK, hiddenSize, numExperts int,
	fault driver.DevicePtr,
) error {
	if numTokens <= 0 || topK <= 0 || hiddenSize <= 0 || numExperts <= 0 {
		return errors.New("mk_moe_combine_tokens: invalid combine dimensions")
	}
	expOutPtr := expertOutputs
	sharedPtr := sharedOutput
	wPtr := routingWeights
	idxPtr := routedExperts
	outPtr := combinedOut
	nTok := int32(numTokens)
	k := int32(topK)
	hDim := int32(hiddenSize)
	nExp := int32(numExperts)
	fPtr := fault
	args := []unsafe.Pointer{
		unsafe.Pointer(&expOutPtr),
		unsafe.Pointer(&sharedPtr),
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&idxPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&k),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&nExp),
		unsafe.Pointer(&fPtr),
	}
	gridX := uint32((hiddenSize + 255) / 256)
	gridY := uint32(numTokens)
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: gridY, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchEmbedNormAtBF16 launches mk_embed_norm_at_bf16.
func LaunchEmbedNormAtBF16(
	fn driver.Function,
	stream driver.Stream,
	embedTable, dTokenIn, normWeight, hiddenOut, normOut driver.DevicePtr,
	hiddenSize int,
	eps float32,
) error {
	if hiddenSize <= 0 {
		return errors.New("mk_embed_norm_at_bf16: hiddenSize must be > 0")
	}
	embPtr := embedTable
	tokPtr := dTokenIn
	nwPtr := normWeight
	hOutPtr := hiddenOut
	nOutPtr := normOut
	hDim := int32(hiddenSize)
	epsVal := eps
	args := []unsafe.Pointer{
		unsafe.Pointer(&embPtr),
		unsafe.Pointer(&tokPtr),
		unsafe.Pointer(&nwPtr),
		unsafe.Pointer(&hOutPtr),
		unsafe.Pointer(&nOutPtr),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&epsVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchAddNormBF16 launches mk_add_norm_bf16.
func LaunchAddNormBF16(
	fn driver.Function,
	stream driver.Stream,
	hiddenInOut, delta, normWeight, normOut, outInvRMS driver.DevicePtr,
	hiddenSize int,
	eps float32,
) error {
	if hiddenSize <= 0 {
		return errors.New("mk_add_norm_bf16: hiddenSize must be > 0")
	}
	hPtr := hiddenInOut
	dPtr := delta
	nwPtr := normWeight
	nOutPtr := normOut
	rmsPtr := outInvRMS
	hDim := int32(hiddenSize)
	epsVal := eps
	args := []unsafe.Pointer{
		unsafe.Pointer(&hPtr),
		unsafe.Pointer(&dPtr),
		unsafe.Pointer(&nwPtr),
		unsafe.Pointer(&nOutPtr),
		unsafe.Pointer(&rmsPtr),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&epsVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchQKVGateAtBF16 launches mk_qkvg_at_bf16.
func LaunchQKVGateAtBF16(
	fn driver.Function,
	stream driver.Stream,
	wQ, wK, wV, wG, x, outQ, kCacheLayer, vCacheLayer, outG, dPos driver.DevicePtr,
	qDim, kvDim, gDim, cols int,
) error {
	totalRows := qDim + 2*kvDim + gDim
	if totalRows <= 0 || cols <= 0 {
		return errors.New("mk_qkvg_at_bf16: invalid dimensions")
	}
	wqPtr, wkPtr, wvPtr, wgPtr := wQ, wK, wV, wG
	xPtr := x
	oqPtr, kcPtr, vcPtr, ogPtr := outQ, kCacheLayer, vCacheLayer, outG
	posPtr := dPos
	qd, kvd, gd, c := int32(qDim), int32(kvDim), int32(gDim), int32(cols)
	args := []unsafe.Pointer{
		unsafe.Pointer(&wqPtr),
		unsafe.Pointer(&wkPtr),
		unsafe.Pointer(&wvPtr),
		unsafe.Pointer(&wgPtr),
		unsafe.Pointer(&xPtr),
		unsafe.Pointer(&oqPtr),
		unsafe.Pointer(&kcPtr),
		unsafe.Pointer(&vcPtr),
		unsafe.Pointer(&ogPtr),
		unsafe.Pointer(&posPtr),
		unsafe.Pointer(&qd),
		unsafe.Pointer(&kvd),
		unsafe.Pointer(&gd),
		unsafe.Pointer(&c),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(totalRows), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchQKNormRoPEAtBF16 launches mk_qk_norm_rope_at_bf16.
func LaunchQKNormRoPEAtBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kCacheLayer, qNormWeight, kNormWeight, dPos driver.DevicePtr,
	numQHeads, numKVHeads, headDim int,
	eps, ropeTheta float32,
) error {
	if numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || headDim%2 != 0 {
		return errors.New("mk_qk_norm_rope_at_bf16: invalid dimensions")
	}
	qPtr, kcPtr := q, kCacheLayer
	qnwPtr, knwPtr := qNormWeight, kNormWeight
	posPtr := dPos
	qh, kvh, hd := int32(numQHeads), int32(numKVHeads), int32(headDim)
	epsVal, thetaVal := eps, ropeTheta
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kcPtr),
		unsafe.Pointer(&qnwPtr),
		unsafe.Pointer(&knwPtr),
		unsafe.Pointer(&posPtr),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&epsVal),
		unsafe.Pointer(&thetaVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads + numKVHeads), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchQKNormRoPETokensBF16 launches mk_qk_norm_rope_tokens_bf16.
func LaunchQKNormRoPETokensBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kCacheLayer, qNormWeight, kNormWeight driver.DevicePtr,
	startPos, numTokens, numQHeads, numKVHeads, headDim int,
	eps, ropeTheta float32,
) error {
	if numTokens <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || headDim%2 != 0 {
		return errors.New("mk_qk_norm_rope_tokens_bf16: invalid dimensions")
	}
	qPtr, kcPtr := q, kCacheLayer
	qnwPtr, knwPtr := qNormWeight, kNormWeight
	sp, nTok := int32(startPos), int32(numTokens)
	qh, kvh, hd := int32(numQHeads), int32(numKVHeads), int32(headDim)
	epsVal, thetaVal := eps, ropeTheta
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kcPtr),
		unsafe.Pointer(&qnwPtr),
		unsafe.Pointer(&knwPtr),
		unsafe.Pointer(&sp),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&epsVal),
		unsafe.Pointer(&thetaVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads + numKVHeads), Y: uint32(numTokens), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchAttentionScoresAtBF16 launches mk_attention_scores_at_bf16.
func LaunchAttentionScoresAtBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kCacheLayer, scores, dPos driver.DevicePtr,
	maxSeqLen, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) error {
	if maxSeqLen <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_attention_scores_at_bf16: invalid dimensions")
	}
	qPtr, kcPtr := q, kCacheLayer
	sPtr := scores
	posPtr := dPos
	msl, qh, kvh, hd, sw := int32(maxSeqLen), int32(numQHeads), int32(numKVHeads), int32(headDim), int32(slidingWindow)
	sc := scale
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kcPtr),
		unsafe.Pointer(&sPtr),
		unsafe.Pointer(&posPtr),
		unsafe.Pointer(&msl),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&sw),
		unsafe.Pointer(&sc),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(maxSeqLen), Y: uint32(numQHeads), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchAttentionOutputAtBF16 launches mk_attention_output_at_bf16.
func LaunchAttentionOutputAtBF16(
	fn driver.Function,
	stream driver.Stream,
	scores, vCacheLayer, gate, attnOut, dPos driver.DevicePtr,
	maxSeqLen, numQHeads, numKVHeads, headDim, slidingWindow int,
) error {
	if maxSeqLen <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_attention_output_at_bf16: invalid dimensions")
	}
	sPtr := scores
	vcPtr, gPtr, outPtr := vCacheLayer, gate, attnOut
	posPtr := dPos
	msl, qh, kvh, hd, sw := int32(maxSeqLen), int32(numQHeads), int32(numKVHeads), int32(headDim), int32(slidingWindow)
	args := []unsafe.Pointer{
		unsafe.Pointer(&sPtr),
		unsafe.Pointer(&vcPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&posPtr),
		unsafe.Pointer(&msl),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&sw),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchArgmaxBlocksBF16 launches the two-stage block-parallel vocabulary argmax
// reduction (mk_argmax_stage1_bf16 followed by mk_argmax_stage2_f32).
func LaunchArgmaxBlocksBF16(
	stage1Fn, stage2Fn driver.Function,
	stream driver.Stream,
	logits, blockVals, blockIdxs, dTokenOut driver.DevicePtr,
	vocabSize, numBlocks int,
) error {
	if vocabSize <= 0 || numBlocks <= 0 {
		return errors.New("mk_argmax_blocks_bf16: vocabSize and numBlocks must be > 0")
	}
	lPtr := logits
	bvPtr := blockVals
	biPtr := blockIdxs
	vs := int32(vocabSize)
	args1 := []unsafe.Pointer{
		unsafe.Pointer(&lPtr),
		unsafe.Pointer(&bvPtr),
		unsafe.Pointer(&biPtr),
		unsafe.Pointer(&vs),
	}
	if err := stage1Fn.LaunchKernel(
		driver.Dim3{X: uint32(numBlocks), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args1,
	); err != nil {
		return fmt.Errorf("mk_argmax_stage1_bf16: %w", err)
	}

	outPtr := dTokenOut
	nb := int32(numBlocks)
	args2 := []unsafe.Pointer{
		unsafe.Pointer(&bvPtr),
		unsafe.Pointer(&biPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nb),
	}
	if err := stage2Fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args2,
	); err != nil {
		return fmt.Errorf("mk_argmax_stage2_f32: %w", err)
	}
	return nil
}

// =============================================================================
// Deterministic Host Reference Functions for MoE and Attention Kernels
// =============================================================================

// SimulateTileLinearBF16 is the deterministic BF16 host reference for
// mk_tile_linear_bf16 and mk_mma_linear{64,128}_bf16.
func SimulateTileLinearBF16(x, weight []uint16, numTokens, inFeatures, outFeatures int) ([]uint16, error) {
	if numTokens <= 0 || inFeatures <= 0 || outFeatures <= 0 {
		return nil, errors.New("SimulateTileLinearBF16: dimensions must be > 0")
	}
	if len(x) != numTokens*inFeatures {
		return nil, fmt.Errorf("SimulateTileLinearBF16: len(x)=%d, want %d", len(x), numTokens*inFeatures)
	}
	if len(weight) != outFeatures*inFeatures {
		return nil, fmt.Errorf("SimulateTileLinearBF16: len(weight)=%d, want %d", len(weight), outFeatures*inFeatures)
	}
	out := make([]uint16, numTokens*outFeatures)
	for m := 0; m < numTokens; m++ {
		xRow := x[m*inFeatures : (m+1)*inFeatures]
		for n := 0; n < outFeatures; n++ {
			wRow := weight[n*inFeatures : (n+1)*inFeatures]
			var acc float32
			for k := 0; k < inFeatures; k++ {
				acc += DecodeBF16(xRow[k]) * DecodeBF16(wRow[k])
			}
			out[m*outFeatures+n] = EncodeBF16(acc)
		}
	}
	return out, nil
}

// SimulateMoEBucketRoutes is the deterministic host reference for mk_moe_bucket_routes.
func SimulateMoEBucketRoutes(topIndices []int32, numTokens, topK, numExperts int) (expertOffsets, sortedTokens, sortedSlots []int32, err error) {
	if numTokens <= 0 || topK <= 0 || numExperts <= 0 || numExperts > 256 {
		return nil, nil, nil, errors.New("SimulateMoEBucketRoutes: invalid dimensions")
	}
	total := numTokens * topK
	if len(topIndices) != total {
		return nil, nil, nil, fmt.Errorf("SimulateMoEBucketRoutes: len(topIndices)=%d, want %d", len(topIndices), total)
	}
	counts := make([]int32, numExperts)
	for _, eid := range topIndices {
		if eid >= 0 && int(eid) < numExperts {
			counts[eid]++
		}
	}
	expertOffsets = make([]int32, numExperts+1)
	writePtr := make([]int32, numExperts)
	var sum int32
	for e := 0; e < numExperts; e++ {
		expertOffsets[e] = sum
		writePtr[e] = sum
		sum += counts[e]
	}
	expertOffsets[numExperts] = sum
	sortedTokens = make([]int32, total)
	sortedSlots = make([]int32, total)
	for idx, eid := range topIndices {
		if eid >= 0 && int(eid) < numExperts {
			dst := writePtr[eid]
			writePtr[eid]++
			sortedTokens[dst] = int32(idx / topK)
			sortedSlots[dst] = int32(idx)
		}
	}
	return expertOffsets, sortedTokens, sortedSlots, nil
}

// SimulateMoECombineTokens is the deterministic host reference for mk_moe_combine_tokens.
func SimulateMoECombineTokens(
	expertOutputs, sharedOutput []uint16,
	routingWeights []float32,
	routedExperts []int32,
	numTokens, topK, hiddenSize, numExperts int,
) ([]uint16, error) {
	if numTokens <= 0 || topK <= 0 || hiddenSize <= 0 || numExperts <= 0 {
		return nil, errors.New("SimulateMoECombineTokens: invalid dimensions")
	}
	if len(expertOutputs) != numTokens*topK*hiddenSize {
		return nil, fmt.Errorf("SimulateMoECombineTokens: len(expertOutputs)=%d, want %d", len(expertOutputs), numTokens*topK*hiddenSize)
	}
	if len(routingWeights) != numTokens*topK || len(routedExperts) != numTokens*topK {
		return nil, errors.New("SimulateMoECombineTokens: mismatched routing slices")
	}
	if len(sharedOutput) != 0 && len(sharedOutput) != numTokens*hiddenSize {
		return nil, errors.New("SimulateMoECombineTokens: mismatched sharedOutput slice")
	}

	out := make([]uint16, numTokens*hiddenSize)
	order := make([]int, topK)
	for tok := 0; tok < numTokens; tok++ {
		tokExp := routedExperts[tok*topK : (tok+1)*topK]
		tokW := routingWeights[tok*topK : (tok+1)*topK]
		for i := 0; i < topK; i++ {
			if tokExp[i] < 0 || int(tokExp[i]) >= numExperts {
				return nil, fmt.Errorf("SimulateMoECombineTokens: expert %d out of range", tokExp[i])
			}
			rank := 0
			for j := 0; j < topK; j++ {
				if tokExp[j] < tokExp[i] || (tokExp[j] == tokExp[i] && j < i) {
					rank++
				}
			}
			order[rank] = i
		}
		for d := 0; d < hiddenSize; d++ {
			var acc float32
			for k := 0; k < topK; k++ {
				slot := order[k]
				w := tokW[slot]
				val := DecodeBF16(expertOutputs[(tok*topK+slot)*hiddenSize+d])
				acc += w * val
			}
			if len(sharedOutput) == numTokens*hiddenSize {
				acc += DecodeBF16(sharedOutput[tok*hiddenSize+d])
			}
			out[tok*hiddenSize+d] = EncodeBF16(acc)
		}
	}
	return out, nil
}

// SimulateAttentionPrefillBF16 is the deterministic host reference for
// mk_attention_prefill_tc_bf16 with causal + sliding-window masking and optional
// post-attention sigmoid output gate.
func SimulateAttentionPrefillBF16(
	q, kCache, vCache, gate []uint16,
	numTokens, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) ([]uint16, error) {
	if numTokens <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil, errors.New("SimulateAttentionPrefillBF16: invalid dimensions")
	}
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	if len(q) != numTokens*qDim || len(kCache) < numTokens*kvDim || len(vCache) < numTokens*kvDim {
		return nil, errors.New("SimulateAttentionPrefillBF16: slice length mismatch")
	}
	if len(gate) != 0 && len(gate) != numTokens*qDim {
		return nil, errors.New("SimulateAttentionPrefillBF16: gate length mismatch")
	}

	out := make([]uint16, numTokens*qDim)
	kvGroup := numQHeads / numKVHeads
	for qt := 0; qt < numTokens; qt++ {
		startK := 0
		if slidingWindow > 0 && qt-slidingWindow+1 > 0 {
			startK = qt - slidingWindow + 1
		}
		for qh := 0; qh < numQHeads; qh++ {
			kvh := qh / kvGroup
			qVec := q[(qt*numQHeads+qh)*headDim : (qt*numQHeads+qh+1)*headDim]
			scores := make([]float32, qt-startK+1)
			maxScore := float32(-math.MaxFloat32)
			for kt := startK; kt <= qt; kt++ {
				kVec := kCache[(kt*numKVHeads+kvh)*headDim : (kt*numKVHeads+kvh+1)*headDim]
				var dot float32
				for d := 0; d < headDim; d++ {
					dot += DecodeBF16(qVec[d]) * DecodeBF16(kVec[d])
				}
				s := dot * scale
				scores[kt-startK] = s
				if s > maxScore {
					maxScore = s
				}
			}
			var denom float32
			probs := make([]float32, len(scores))
			for i, s := range scores {
				p := float32(math.Exp(float64(s - maxScore)))
				probs[i] = p
				denom += p
			}
			invDenom := float32(0)
			if denom > 0 {
				invDenom = 1.0 / denom
			}
			outVec := out[(qt*numQHeads+qh)*headDim : (qt*numQHeads+qh+1)*headDim]
			for d := 0; d < headDim; d++ {
				var acc float32
				for kt := startK; kt <= qt; kt++ {
					vVec := vCache[(kt*numKVHeads+kvh)*headDim : (kt*numKVHeads+kvh+1)*headDim]
					acc += probs[kt-startK] * invDenom * DecodeBF16(vVec[d])
				}
				if len(gate) == numTokens*qDim {
					g := DecodeBF16(gate[(qt*numQHeads+qh)*headDim+d])
					sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
					acc *= sig
				}
				outVec[d] = EncodeBF16(acc)
			}
		}
	}
	return out, nil
}

// =============================================================================
// Batched Paged FlashDecoding + cudakv.PagedCache + Graph Bucket Capture
// =============================================================================

// PagedDecodeBucketSizes defines the captured CUDA Graph batch buckets B for
// continuous-batching paged FlashDecoding.
var PagedDecodeBucketSizes = []int{1, 2, 4, 8, 16, 32}

// SelectPagedDecodeBucket returns the smallest captured graph bucket B in
// {1, 2, 4, 8, 16, 32} that can accommodate activeBatch sequences.
func SelectPagedDecodeBucket(activeBatch int) (int, error) {
	if activeBatch <= 0 {
		return 0, errors.New("SelectPagedDecodeBucket: activeBatch must be > 0")
	}
	for _, b := range PagedDecodeBucketSizes {
		if activeBatch <= b {
			return b, nil
		}
	}
	return 0, fmt.Errorf("SelectPagedDecodeBucket: activeBatch %d exceeds max bucket %d",
		activeBatch, PagedDecodeBucketSizes[len(PagedDecodeBucketSizes)-1])
}

// LaunchPagedKVAppendBF16 launches mk_paged_kv_append_bf16 to write a batch of B
// new token K and V vectors into physical KV page pools using block_table and seq_lens.
func LaunchPagedKVAppendBF16(
	fn driver.Function,
	stream driver.Stream,
	kPool, vPool, kNew, vNew, dBlockTable, dSeqLens driver.DevicePtr,
	batchSize, blockSize, blockTableStride, numKVHeads, headDim int,
) error {
	if batchSize <= 0 || blockSize <= 0 || blockTableStride <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_paged_kv_append_bf16: invalid dimensions")
	}
	kpPtr, vpPtr := kPool, vPool
	knPtr, vnPtr := kNew, vNew
	btPtr, slPtr := dBlockTable, dSeqLens
	bSz := int32(batchSize)
	blkSz := int32(blockSize)
	btStride := int32(blockTableStride)
	kvh := int32(numKVHeads)
	hd := int32(headDim)
	args := []unsafe.Pointer{
		unsafe.Pointer(&kpPtr),
		unsafe.Pointer(&vpPtr),
		unsafe.Pointer(&knPtr),
		unsafe.Pointer(&vnPtr),
		unsafe.Pointer(&btPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&blkSz),
		unsafe.Pointer(&btStride),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numKVHeads), Y: uint32(batchSize), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchPagedAttentionScoresBF16 launches mk_paged_attention_scores_bf16 over a
// batch of B sequences of mixed lengths reading K via block_table.
func LaunchPagedAttentionScoresBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kPool, scores, dBlockTable, dSeqLens driver.DevicePtr,
	batchSize, maxSeqLen, blockSize, blockTableStride, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) error {
	if batchSize <= 0 || maxSeqLen <= 0 || blockSize <= 0 || blockTableStride <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_paged_attention_scores_bf16: invalid dimensions")
	}
	qPtr, kpPtr := q, kPool
	sPtr := scores
	btPtr, slPtr := dBlockTable, dSeqLens
	bSz := int32(batchSize)
	msl := int32(maxSeqLen)
	blkSz := int32(blockSize)
	btStride := int32(blockTableStride)
	qh := int32(numQHeads)
	kvh := int32(numKVHeads)
	hd := int32(headDim)
	sw := int32(slidingWindow)
	sc := scale
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kpPtr),
		unsafe.Pointer(&sPtr),
		unsafe.Pointer(&btPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&msl),
		unsafe.Pointer(&blkSz),
		unsafe.Pointer(&btStride),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&sw),
		unsafe.Pointer(&sc),
	}
	gridX := uint32(maxSeqLen)
	if gridX > 256 {
		gridX = 256
	}
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: uint32(numQHeads), Z: uint32(batchSize)},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchBatchedEmbedNormBF16 launches mk_batched_embed_norm_bf16 for B sequences.
func LaunchBatchedEmbedNormBF16(
	fn driver.Function,
	stream driver.Stream,
	embedTable, dTokensIn, normWeight, hiddenOut, normOut driver.DevicePtr,
	batchSize, hiddenSize int,
	eps float32,
) error {
	if batchSize <= 0 || hiddenSize <= 0 {
		return errors.New("mk_batched_embed_norm_bf16: invalid dimensions")
	}
	embPtr, tokPtr, nwPtr, hOutPtr, nOutPtr := embedTable, dTokensIn, normWeight, hiddenOut, normOut
	bSz := int32(batchSize)
	hDim := int32(hiddenSize)
	epsVal := eps
	args := []unsafe.Pointer{
		unsafe.Pointer(&embPtr),
		unsafe.Pointer(&tokPtr),
		unsafe.Pointer(&nwPtr),
		unsafe.Pointer(&hOutPtr),
		unsafe.Pointer(&nOutPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&epsVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(batchSize), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchBatchedAddNormBF16 launches mk_batched_add_norm_bf16 for B sequences.
func LaunchBatchedAddNormBF16(
	fn driver.Function,
	stream driver.Stream,
	hiddenInOut, delta, normWeight, normOut, outInvRMS driver.DevicePtr,
	batchSize, hiddenSize int,
	eps float32,
) error {
	if batchSize <= 0 || hiddenSize <= 0 {
		return errors.New("mk_batched_add_norm_bf16: invalid dimensions")
	}
	hPtr, dPtr, nwPtr, nOutPtr, rmsPtr := hiddenInOut, delta, normWeight, normOut, outInvRMS
	bSz := int32(batchSize)
	hDim := int32(hiddenSize)
	epsVal := eps
	args := []unsafe.Pointer{
		unsafe.Pointer(&hPtr),
		unsafe.Pointer(&dPtr),
		unsafe.Pointer(&nwPtr),
		unsafe.Pointer(&nOutPtr),
		unsafe.Pointer(&rmsPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&hDim),
		unsafe.Pointer(&epsVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(batchSize), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchBatchedQKNormRoPEBF16 launches mk_batched_qk_norm_rope_bf16 for B sequences,
// rotating each sequence b by position seq_lens[b] - 1.
func LaunchBatchedQKNormRoPEBF16(
	fn driver.Function,
	stream driver.Stream,
	q, kNew, qNormWeight, kNormWeight, dSeqLens driver.DevicePtr,
	batchSize, numQHeads, numKVHeads, headDim int,
	eps, ropeTheta float32,
) error {
	if batchSize <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || headDim%2 != 0 {
		return errors.New("mk_batched_qk_norm_rope_bf16: invalid dimensions")
	}
	qPtr, kPtr, qnwPtr, knwPtr, slPtr := q, kNew, qNormWeight, kNormWeight, dSeqLens
	bSz := int32(batchSize)
	qh := int32(numQHeads)
	kvh := int32(numKVHeads)
	hd := int32(headDim)
	epsVal := eps
	thetaVal := ropeTheta
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kPtr),
		unsafe.Pointer(&qnwPtr),
		unsafe.Pointer(&knwPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&epsVal),
		unsafe.Pointer(&thetaVal),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads + numKVHeads), Y: uint32(batchSize), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchBatchedArgmaxBF16 launches mk_batched_argmax_bf16 for B sequences.
func LaunchBatchedArgmaxBF16(
	fn driver.Function,
	stream driver.Stream,
	logits, dTokensOut driver.DevicePtr,
	batchSize, vocabSize int,
) error {
	if batchSize <= 0 || vocabSize <= 0 {
		return errors.New("mk_batched_argmax_bf16: invalid dimensions")
	}
	lPtr, outPtr := logits, dTokensOut
	bSz := int32(batchSize)
	vs := int32(vocabSize)
	args := []unsafe.Pointer{
		unsafe.Pointer(&lPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&vs),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(batchSize), Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchPagedAttentionOutputBF16 launches mk_paged_attention_output_bf16 over a
// batch of B sequences of mixed lengths reading V via block_table.
func LaunchPagedAttentionOutputBF16(
	fn driver.Function,
	stream driver.Stream,
	scores, vPool, gate, attnOut, dBlockTable, dSeqLens driver.DevicePtr,
	batchSize, maxSeqLen, blockSize, blockTableStride, numQHeads, numKVHeads, headDim, slidingWindow int,
) error {
	if batchSize <= 0 || maxSeqLen <= 0 || blockSize <= 0 || blockTableStride <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("mk_paged_attention_output_bf16: invalid dimensions")
	}
	sPtr := scores
	vpPtr, gPtr, outPtr := vPool, gate, attnOut
	btPtr, slPtr := dBlockTable, dSeqLens
	bSz := int32(batchSize)
	msl := int32(maxSeqLen)
	blkSz := int32(blockSize)
	btStride := int32(blockTableStride)
	qh := int32(numQHeads)
	kvh := int32(numKVHeads)
	hd := int32(headDim)
	sw := int32(slidingWindow)
	args := []unsafe.Pointer{
		unsafe.Pointer(&sPtr),
		unsafe.Pointer(&vpPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&btPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&msl),
		unsafe.Pointer(&blkSz),
		unsafe.Pointer(&btStride),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&sw),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads), Y: uint32(batchSize), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, args,
	)
}

// MaxPagedFlashDecodeSplits is the maximum sequence-split factor allocated for
// split-KV paged FlashDecoding.
const MaxPagedFlashDecodeSplits = 64

// ChoosePagedFlashDecodeSplits chooses a KV split factor S in [1, MaxPagedFlashDecodeSplits]
// so that batchSize * numKVHeads * S fills the 48 SMs on GB10 while keeping at
// least 32 tokens per split.
func ChoosePagedFlashDecodeSplits(batchSize, numKVHeads, maxSeqLen, blockSize int) int {
	if batchSize <= 0 || numKVHeads <= 0 || maxSeqLen <= 0 {
		return 1
	}
	baseCTAs := batchSize * numKVHeads
	targetCTAs := 48
	if maxSeqLen >= 16384 && baseCTAs <= 4 {
		targetCTAs = 96
	}
	splits := (targetCTAs + baseCTAs - 1) / baseCTAs
	if maxSeqLen >= 4096 && splits < 2 {
		splits = 2
	}
	if maxSeqLen >= 16384 && splits < 4 {
		splits = 4
	}
	minTokensPerSplit := 32
	if blockSize > minTokensPerSplit {
		minTokensPerSplit = blockSize
	}
	maxBySeq := (maxSeqLen + minTokensPerSplit - 1) / minTokensPerSplit
	if maxBySeq < 1 {
		maxBySeq = 1
	}
	if splits > maxBySeq {
		splits = maxBySeq
	}
	if splits < 1 {
		splits = 1
	}
	if splits > MaxPagedFlashDecodeSplits {
		splits = MaxPagedFlashDecodeSplits
	}
	return splits
}

// LaunchKVCopyBWBF16 launches mk_kv_copy_bw_bf16 to measure achieved device memory
// copy bandwidth across all 48 SMs for a total transfer of totalMovedBytes (half read
// from src, half written to dst).
func LaunchKVCopyBWBF16(
	fn driver.Function,
	stream driver.Stream,
	src, dst driver.DevicePtr,
	totalMovedBytes int64,
) error {
	nVec4 := totalMovedBytes / 32
	if nVec4 <= 0 {
		return errors.New("mk_kv_copy_bw_bf16: totalMovedBytes must be >= 32")
	}
	srcPtr, dstPtr := src, dst
	n := nVec4
	args := []unsafe.Pointer{
		unsafe.Pointer(&srcPtr),
		unsafe.Pointer(&dstPtr),
		unsafe.Pointer(&n),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 192, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0, stream, args,
	)
}

// LaunchPagedFlashDecodeSplitKVBF16 launches mk_paged_flash_decode_split_kv_bf16
// followed by mk_paged_flash_decode_reduce_bf16 to partition the KV sequence across
// numSplits chunks per (batch, kv_head) and combine partial outputs via log-sum-exp.
func LaunchPagedFlashDecodeSplitKVBF16(
	splitFn, reduceFn driver.Function,
	stream driver.Stream,
	q, kPool, vPool, partialM, partialL, partialOut, gate, attnOut, dBlockTable, dSeqLens driver.DevicePtr,
	batchSize, maxSeqLen, blockSize, blockTableStride, numQHeads, numKVHeads, headDim, slidingWindow, numSplits int,
	scale float32,
) error {
	if batchSize <= 0 || maxSeqLen <= 0 || blockSize <= 0 || blockTableStride <= 0 ||
		numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || numSplits <= 0 || numSplits > MaxPagedFlashDecodeSplits {
		return errors.New("mk_paged_flash_decode_split_kv_bf16: invalid dimensions")
	}
	qPtr, kpPtr, vpPtr := q, kPool, vPool
	pmPtr, plPtr, poPtr := partialM, partialL, partialOut
	btPtr, slPtr := dBlockTable, dSeqLens
	bSz := int32(batchSize)
	msl := int32(maxSeqLen)
	blkSz := int32(blockSize)
	btStride := int32(blockTableStride)
	qh := int32(numQHeads)
	kvh := int32(numKVHeads)
	hd := int32(headDim)
	sw := int32(slidingWindow)
	ns := int32(numSplits)
	sc := scale
	splitArgs := []unsafe.Pointer{
		unsafe.Pointer(&qPtr),
		unsafe.Pointer(&kpPtr),
		unsafe.Pointer(&vpPtr),
		unsafe.Pointer(&pmPtr),
		unsafe.Pointer(&plPtr),
		unsafe.Pointer(&poPtr),
		unsafe.Pointer(&btPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&msl),
		unsafe.Pointer(&blkSz),
		unsafe.Pointer(&btStride),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&kvh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&sw),
		unsafe.Pointer(&ns),
		unsafe.Pointer(&sc),
	}
	if err := splitFn.LaunchKernel(
		driver.Dim3{X: uint32(numSplits), Y: uint32(numKVHeads), Z: uint32(batchSize)},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, splitArgs,
	); err != nil {
		return fmt.Errorf("mk_paged_flash_decode_split_kv_bf16: %w", err)
	}

	gPtr, outPtr := gate, attnOut
	reduceArgs := []unsafe.Pointer{
		unsafe.Pointer(&pmPtr),
		unsafe.Pointer(&plPtr),
		unsafe.Pointer(&poPtr),
		unsafe.Pointer(&gPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&slPtr),
		unsafe.Pointer(&bSz),
		unsafe.Pointer(&qh),
		unsafe.Pointer(&hd),
		unsafe.Pointer(&ns),
	}
	if err := reduceFn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads), Y: uint32(batchSize), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0, stream, reduceArgs,
	); err != nil {
		return fmt.Errorf("mk_paged_flash_decode_reduce_bf16: %w", err)
	}
	return nil
}

// BatchedPagedKVPool wires nvidia/x/cudakv.PagedCache to BF16 physical KV page
// pools and exports padded [B, maxBlocksPerSeq] block_table and [B] seq_lens
// tensors for batched paged FlashDecoding.
type BatchedPagedKVPool struct {
	Cache           *cudakv.PagedCache
	NumKVHeads      int
	HeadDim         int
	BlockSize       int
	TotalBlocks     int
	MaxSeqLen       int
	MaxBlocksPerSeq int
	SeqLengths      map[int64]int
	AllocatedSeqs   map[int64]bool
	KPool           []uint16
	VPool           []uint16
}

// NewBatchedPagedKVPool creates a BatchedPagedKVPool backed by cudakv.PagedCache.
func NewBatchedPagedKVPool(numKVHeads, headDim, blockSize, totalBlocks, maxSeqLen int) (*BatchedPagedKVPool, error) {
	if numKVHeads <= 0 || headDim <= 0 || blockSize <= 0 || totalBlocks <= 0 || maxSeqLen <= 0 {
		return nil, errors.New("NewBatchedPagedKVPool: dimensions must be > 0")
	}
	cache, err := cudakv.NewTestPagedCache(1, numKVHeads, headDim, blockSize, totalBlocks)
	if err != nil {
		return nil, fmt.Errorf("NewBatchedPagedKVPool: %w", err)
	}
	maxBlocksPerSeq := (maxSeqLen + blockSize - 1) / blockSize
	poolElems := totalBlocks * blockSize * numKVHeads * headDim
	return &BatchedPagedKVPool{
		Cache:           cache,
		NumKVHeads:      numKVHeads,
		HeadDim:         headDim,
		BlockSize:       blockSize,
		TotalBlocks:     totalBlocks,
		MaxSeqLen:       maxSeqLen,
		MaxBlocksPerSeq: maxBlocksPerSeq,
		SeqLengths:      make(map[int64]int),
		AllocatedSeqs:   make(map[int64]bool),
		KPool:           make([]uint16, poolElems),
		VPool:           make([]uint16, poolElems),
	}, nil
}

// AllocSequence registers a sequence in cudakv.PagedCache with promptTokens initial tokens.
func (p *BatchedPagedKVPool) AllocSequence(seqID int64, promptTokens int) error {
	if p == nil || p.Cache == nil {
		return errors.New("BatchedPagedKVPool.AllocSequence: nil pool")
	}
	if promptTokens < 0 || promptTokens > p.MaxSeqLen {
		return fmt.Errorf("BatchedPagedKVPool.AllocSequence: promptTokens %d out of range [0, %d]", promptTokens, p.MaxSeqLen)
	}
	if err := p.Cache.AllocSequence(seqID, promptTokens); err != nil {
		return err
	}
	p.SeqLengths[seqID] = promptTokens
	p.AllocatedSeqs[seqID] = true
	return nil
}

// AppendTokenHost appends a single token's K/V vectors ([numKVHeads * headDim] BF16)
// for seqID, allocating a new physical page block via cudakv.PagedCache when crossing
// a block boundary.
func (p *BatchedPagedKVPool) AppendTokenHost(seqID int64, kTok, vTok []uint16) error {
	if p == nil || p.Cache == nil {
		return errors.New("BatchedPagedKVPool.AppendTokenHost: nil pool")
	}
	kvDim := p.NumKVHeads * p.HeadDim
	if len(kTok) != kvDim || len(vTok) != kvDim {
		return fmt.Errorf("BatchedPagedKVPool.AppendTokenHost: len(kTok)=%d len(vTok)=%d, want %d", len(kTok), len(vTok), kvDim)
	}
	curLen := p.SeqLengths[seqID]
	if curLen+1 > p.MaxSeqLen {
		return fmt.Errorf("BatchedPagedKVPool.AppendTokenHost: seq %d length %d exceeds MaxSeqLen %d", seqID, curLen+1, p.MaxSeqLen)
	}
	if !p.AllocatedSeqs[seqID] {
		if err := p.Cache.AllocSequence(seqID, 1); err != nil {
			return err
		}
		p.AllocatedSeqs[seqID] = true
	} else {
		if err := p.Cache.AppendToken(seqID); err != nil {
			return err
		}
	}
	tokenPos := curLen
	p.SeqLengths[seqID] = curLen + 1
	blocks := p.Cache.BlockTable(seqID)
	logicalBlock := tokenPos / p.BlockSize
	blockOffset := tokenPos % p.BlockSize
	if logicalBlock < 0 || logicalBlock >= len(blocks) {
		return fmt.Errorf("BatchedPagedKVPool.AppendTokenHost: logical block %d out of range %d", logicalBlock, len(blocks))
	}
	physBlock := blocks[logicalBlock]
	dstBase := (physBlock*p.BlockSize + blockOffset) * kvDim
	copy(p.KPool[dstBase:dstBase+kvDim], kTok)
	copy(p.VPool[dstBase:dstBase+kvDim], vTok)
	return nil
}

// AdvanceBatchStep advances each active sequence in seqIDs by 1 token in cudakv.PagedCache
// so that newly required physical blocks are allocated prior to launching mk_paged_kv_append_bf16.
func (p *BatchedPagedKVPool) AdvanceBatchStep(seqIDs []int64) error {
	if p == nil || p.Cache == nil {
		return errors.New("BatchedPagedKVPool.AdvanceBatchStep: nil pool")
	}
	for _, seqID := range seqIDs {
		curLen := p.SeqLengths[seqID]
		if curLen+1 > p.MaxSeqLen {
			return fmt.Errorf("BatchedPagedKVPool.AdvanceBatchStep: seq %d length %d exceeds MaxSeqLen %d", seqID, curLen+1, p.MaxSeqLen)
		}
		if !p.AllocatedSeqs[seqID] {
			if err := p.Cache.AllocSequence(seqID, 1); err != nil {
				return err
			}
			p.AllocatedSeqs[seqID] = true
		} else {
			if err := p.Cache.AppendToken(seqID); err != nil {
				return err
			}
		}
		p.SeqLengths[seqID] = curLen + 1
	}
	return nil
}

// FreeSequence releases all physical blocks held by seqID back to cudakv.PagedCache.
func (p *BatchedPagedKVPool) FreeSequence(seqID int64) {
	if p == nil || p.Cache == nil {
		return
	}
	p.Cache.FreeSequence(seqID)
	delete(p.SeqLengths, seqID)
	delete(p.AllocatedSeqs, seqID)
}

// BuildBlockTableAndSeqLens exports the flattened [bucketB, MaxBlocksPerSeq] int32
// block_table and [bucketB] int32 seq_lens for a batch of active sequences padded
// up to bucketB. Inactive padding slots receive seq_lens[b] = 0 and block_table = -1.
func (p *BatchedPagedKVPool) BuildBlockTableAndSeqLens(seqIDs []int64, bucketB int) (blockTable []int32, seqLens []int32, err error) {
	if p == nil || p.Cache == nil {
		return nil, nil, errors.New("BatchedPagedKVPool.BuildBlockTableAndSeqLens: nil pool")
	}
	if bucketB <= 0 || len(seqIDs) > bucketB {
		return nil, nil, fmt.Errorf("BatchedPagedKVPool.BuildBlockTableAndSeqLens: active=%d exceeds bucketB=%d", len(seqIDs), bucketB)
	}
	blockTable = make([]int32, bucketB*p.MaxBlocksPerSeq)
	for i := range blockTable {
		blockTable[i] = -1
	}
	seqLens = make([]int32, bucketB)
	for b, seqID := range seqIDs {
		seqLen := p.SeqLengths[seqID]
		seqLens[b] = int32(seqLen)
		blocks := p.Cache.BlockTable(seqID)
		if len(blocks) > p.MaxBlocksPerSeq {
			return nil, nil, fmt.Errorf("BatchedPagedKVPool.BuildBlockTableAndSeqLens: seq %d has %d blocks > MaxBlocksPerSeq %d",
				seqID, len(blocks), p.MaxBlocksPerSeq)
		}
		rowOff := b * p.MaxBlocksPerSeq
		for lb, phys := range blocks {
			blockTable[rowOff+lb] = int32(phys)
		}
	}
	return blockTable, seqLens, nil
}

// Close releases the underlying cudakv.PagedCache.
func (p *BatchedPagedKVPool) Close() error {
	if p == nil || p.Cache == nil {
		return nil
	}
	err := p.Cache.Close()
	p.Cache = nil
	return err
}

// SimulateContiguousAttentionDecodeBF16 is the deterministic single-sequence
// decode attention host reference matching mk_attention_scores_at_bf16 +
// mk_attention_output_at_bf16 over a contiguous KV cache [seqLen, numKVHeads, headDim].
func SimulateContiguousAttentionDecodeBF16(
	q, kCache, vCache, gate []uint16,
	seqLen, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) ([]uint16, error) {
	if seqLen <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil, errors.New("SimulateContiguousAttentionDecodeBF16: invalid dimensions")
	}
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	if len(q) != qDim || len(kCache) < seqLen*kvDim || len(vCache) < seqLen*kvDim {
		return nil, errors.New("SimulateContiguousAttentionDecodeBF16: slice length mismatch")
	}
	if len(gate) != 0 && len(gate) != qDim {
		return nil, errors.New("SimulateContiguousAttentionDecodeBF16: gate length mismatch")
	}

	out := make([]uint16, qDim)
	startPos := 0
	if slidingWindow > 0 && seqLen > slidingWindow {
		startPos = seqLen - slidingWindow
	}
	kvGroup := numQHeads / numKVHeads
	for qh := 0; qh < numQHeads; qh++ {
		kvh := qh / kvGroup
		qVec := q[qh*headDim : (qh+1)*headDim]
		scores := make([]float32, seqLen)
		maxScore := float32(-math.MaxFloat32)
		for t := startPos; t < seqLen; t++ {
			kVec := kCache[(t*numKVHeads+kvh)*headDim : (t*numKVHeads+kvh+1)*headDim]
			var dot float32
			for d := 0; d < headDim; d++ {
				dot += DecodeBF16(qVec[d]) * DecodeBF16(kVec[d])
			}
			s := dot * scale
			scores[t] = s
			if s > maxScore {
				maxScore = s
			}
		}
		var denom float32
		for t := startPos; t < seqLen; t++ {
			denom += float32(math.Exp(float64(scores[t] - maxScore)))
		}
		var invDenom float32
		if denom > 0 {
			invDenom = 1.0 / denom
		}
		for d := 0; d < headDim; d++ {
			var acc float32
			for t := startPos; t < seqLen; t++ {
				p := float32(math.Exp(float64(scores[t]-maxScore))) * invDenom
				vVec := vCache[(t*numKVHeads+kvh)*headDim : (t*numKVHeads+kvh+1)*headDim]
				acc += p * DecodeBF16(vVec[d])
			}
			outIdx := qh*headDim + d
			if len(gate) == qDim {
				g := DecodeBF16(gate[outIdx])
				sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
				acc *= sig
			}
			out[outIdx] = EncodeBF16(acc)
		}
	}
	return out, nil
}

// SimulatePagedKVAppendBF16 is the deterministic host reference for mk_paged_kv_append_bf16.
func SimulatePagedKVAppendBF16(
	kPool, vPool, kNew, vNew []uint16,
	blockTable, seqLens []int32,
	batchSize, blockSize, blockTableStride, numKVHeads, headDim int,
) error {
	if batchSize <= 0 || blockSize <= 0 || blockTableStride <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return errors.New("SimulatePagedKVAppendBF16: invalid dimensions")
	}
	kvDim := numKVHeads * headDim
	if len(kNew) < batchSize*kvDim || len(vNew) < batchSize*kvDim || len(seqLens) < batchSize {
		return errors.New("SimulatePagedKVAppendBF16: input slice too small")
	}
	for b := 0; b < batchSize; b++ {
		seqLen := int(seqLens[b])
		tokenPos := seqLen - 1
		if tokenPos < 0 {
			continue
		}
		logicalBlock := tokenPos / blockSize
		blockOffset := tokenPos % blockSize
		if logicalBlock < 0 || logicalBlock >= blockTableStride {
			continue
		}
		btIdx := b*blockTableStride + logicalBlock
		if btIdx < 0 || btIdx >= len(blockTable) {
			continue
		}
		physBlock := int(blockTable[btIdx])
		if physBlock < 0 {
			continue
		}
		srcBase := b * kvDim
		dstBase := (physBlock*blockSize + blockOffset) * kvDim
		if dstBase+kvDim > len(kPool) || dstBase+kvDim > len(vPool) {
			return fmt.Errorf("SimulatePagedKVAppendBF16: physBlock %d out of pool bounds", physBlock)
		}
		copy(kPool[dstBase:dstBase+kvDim], kNew[srcBase:srcBase+kvDim])
		copy(vPool[dstBase:dstBase+kvDim], vNew[srcBase:srcBase+kvDim])
	}
	return nil
}

// SimulatePagedAttentionDecodeBF16 is the deterministic host reference for
// mk_paged_attention_scores_bf16 + mk_paged_attention_output_bf16. Passing a
// mutated blockTableStride (e.g. maxBlocksPerSeq + 1) reproduces the exact stride
// indexing fault as on the GPU.
func SimulatePagedAttentionDecodeBF16(
	q, kPool, vPool, gate []uint16,
	blockTable, seqLens []int32,
	batchSize, maxSeqLen, blockSize, blockTableStride, numQHeads, numKVHeads, headDim, slidingWindow int,
	scale float32,
) ([]uint16, error) {
	if batchSize <= 0 || maxSeqLen <= 0 || blockSize <= 0 || blockTableStride <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil, errors.New("SimulatePagedAttentionDecodeBF16: invalid dimensions")
	}
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	if len(q) < batchSize*qDim || len(seqLens) < batchSize {
		return nil, errors.New("SimulatePagedAttentionDecodeBF16: input slice too small")
	}
	if len(gate) != 0 && len(gate) < batchSize*qDim {
		return nil, errors.New("SimulatePagedAttentionDecodeBF16: gate slice too small")
	}

	out := make([]uint16, batchSize*qDim)
	kvGroup := numQHeads / numKVHeads
	for b := 0; b < batchSize; b++ {
		seqLen := int(seqLens[b])
		if seqLen <= 0 {
			continue
		}
		if seqLen > maxSeqLen {
			seqLen = maxSeqLen
		}
		startPos := 0
		if slidingWindow > 0 && seqLen > slidingWindow {
			startPos = seqLen - slidingWindow
		}
		for qh := 0; qh < numQHeads; qh++ {
			kvh := qh / kvGroup
			qVec := q[(b*numQHeads+qh)*headDim : (b*numQHeads+qh+1)*headDim]
			scores := make([]float32, maxSeqLen)
			for i := range scores {
				scores[i] = -math.MaxFloat32
			}
			for keyPos := startPos; keyPos < seqLen; keyPos++ {
				logicalBlock := keyPos / blockSize
				blockOffset := keyPos % blockSize
				if logicalBlock < 0 || logicalBlock >= blockTableStride {
					continue
				}
				btIdx := b*blockTableStride + logicalBlock
				if btIdx < 0 || btIdx >= len(blockTable) {
					continue
				}
				physBlock := int(blockTable[btIdx])
				if physBlock < 0 {
					continue
				}
				kBase := (physBlock*blockSize+blockOffset)*kvDim + kvh*headDim
				if kBase+headDim > len(kPool) {
					continue
				}
				kVec := kPool[kBase : kBase+headDim]
				var dot float32
				for d := 0; d < headDim; d++ {
					dot += DecodeBF16(qVec[d]) * DecodeBF16(kVec[d])
				}
				scores[keyPos] = dot * scale
			}

			maxScore := float32(-math.MaxFloat32)
			for t := startPos; t < seqLen; t++ {
				if scores[t] > maxScore {
					maxScore = scores[t]
				}
			}
			var denom float32
			for t := startPos; t < seqLen; t++ {
				denom += float32(math.Exp(float64(scores[t] - maxScore)))
			}
			var invDenom float32
			if denom > 0 {
				invDenom = 1.0 / denom
			}

			for d := 0; d < headDim; d++ {
				var acc float32
				for t := startPos; t < seqLen; t++ {
					logicalBlock := t / blockSize
					blockOffset := t % blockSize
					if logicalBlock < 0 || logicalBlock >= blockTableStride {
						continue
					}
					btIdx := b*blockTableStride + logicalBlock
					if btIdx < 0 || btIdx >= len(blockTable) {
						continue
					}
					physBlock := int(blockTable[btIdx])
					if physBlock < 0 {
						continue
					}
					vBase := (physBlock*blockSize+blockOffset)*kvDim + kvh*headDim
					if vBase+headDim > len(vPool) {
						continue
					}
					p := float32(math.Exp(float64(scores[t]-maxScore))) * invDenom
					acc += p * DecodeBF16(vPool[vBase+d])
				}
				outIdx := (b*numQHeads+qh)*headDim + d
				if len(gate) >= batchSize*qDim {
					g := DecodeBF16(gate[outIdx])
					sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
					acc *= sig
				}
				out[outIdx] = EncodeBF16(acc)
			}
		}
	}
	return out, nil
}

// SimulatePagedFlashDecodeSplitKVBF16 is the deterministic host reference for
// mk_paged_flash_decode_split_kv_bf16 + mk_paged_flash_decode_reduce_bf16 across
// numSplits sequence chunks per (batch, kv_head) using online softmax per split
// followed by a log-sum-exp combine. Passing a mutated blockTableStride (e.g.
// maxBlocksPerSeq + 1) reproduces the exact stride indexing fault as on the GPU.
func SimulatePagedFlashDecodeSplitKVBF16(
	q, kPool, vPool, gate []uint16,
	blockTable, seqLens []int32,
	batchSize, maxSeqLen, blockSize, blockTableStride, numQHeads, numKVHeads, headDim, slidingWindow, numSplits int,
	scale float32,
) ([]uint16, error) {
	if batchSize <= 0 || maxSeqLen <= 0 || blockSize <= 0 || blockTableStride <= 0 ||
		numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || numSplits <= 0 {
		return nil, errors.New("SimulatePagedFlashDecodeSplitKVBF16: invalid dimensions")
	}
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	if len(q) < batchSize*qDim || len(seqLens) < batchSize {
		return nil, errors.New("SimulatePagedFlashDecodeSplitKVBF16: input slice too small")
	}
	if len(gate) != 0 && len(gate) < batchSize*qDim {
		return nil, errors.New("SimulatePagedFlashDecodeSplitKVBF16: gate slice too small")
	}

	out := make([]uint16, batchSize*qDim)
	kvGroup := numQHeads / numKVHeads
	for b := 0; b < batchSize; b++ {
		seqLen := int(seqLens[b])
		if seqLen <= 0 {
			continue
		}
		activeEnd := seqLen
		if activeEnd > maxSeqLen {
			activeEnd = maxSeqLen
		}
		startPos := 0
		if slidingWindow > 0 && seqLen > slidingWindow {
			startPos = seqLen - slidingWindow
		}
		totalTokens := 0
		if activeEnd > startPos {
			totalTokens = activeEnd - startPos
		}
		tokensPerSplit := ((totalTokens+numSplits-1)/numSplits + 7) &^ 7

		for qh := 0; qh < numQHeads; qh++ {
			kvh := qh / kvGroup
			qVec := q[(b*numQHeads+qh)*headDim : (b*numQHeads+qh+1)*headDim]
			partM := make([]float32, numSplits)
			partL := make([]float32, numSplits)
			partOut := make([]float32, numSplits*headDim)

			for s := 0; s < numSplits; s++ {
				partM[s] = -math.MaxFloat32
				chunkStart := startPos + s*tokensPerSplit
				chunkEnd := chunkStart + tokensPerSplit
				if chunkEnd > activeEnd {
					chunkEnd = activeEnd
				}
				if chunkStart >= chunkEnd {
					continue
				}
				mCur := float32(-math.MaxFloat32)
				var lCur float32
				acc := make([]float32, headDim)
				for tok := chunkStart; tok < chunkEnd; tok++ {
					logicalBlock := tok / blockSize
					blockOffset := tok % blockSize
					if logicalBlock < 0 || logicalBlock >= blockTableStride {
						continue
					}
					btIdx := b*blockTableStride + logicalBlock
					if btIdx < 0 || btIdx >= len(blockTable) {
						continue
					}
					physBlock := int(blockTable[btIdx])
					if physBlock < 0 {
						continue
					}
					kvBase := (physBlock*blockSize+blockOffset)*kvDim + kvh*headDim
					if kvBase+headDim > len(kPool) || kvBase+headDim > len(vPool) {
						continue
					}
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += DecodeBF16(qVec[d]) * DecodeBF16(kPool[kvBase+d])
					}
					score := dot * scale
					mNew := mCur
					if score > mNew {
						mNew = score
					}
					var expPrev float32
					if mCur > -math.MaxFloat32*0.5 {
						expPrev = float32(math.Exp(float64(mCur - mNew)))
					}
					p := float32(math.Exp(float64(score - mNew)))
					lCur = lCur*expPrev + p
					mCur = mNew
					for d := 0; d < headDim; d++ {
						acc[d] = acc[d]*expPrev + p*DecodeBF16(vPool[kvBase+d])
					}
				}
				if lCur > 0 {
					partM[s] = mCur
					partL[s] = lCur
					copy(partOut[s*headDim:(s+1)*headDim], acc)
				}
			}

			mMax := float32(-math.MaxFloat32)
			for s := 0; s < numSplits; s++ {
				if partL[s] > 0 && partM[s] > mMax {
					mMax = partM[s]
				}
			}
			var denom float32
			if mMax > -math.MaxFloat32*0.5 {
				for s := 0; s < numSplits; s++ {
					if partL[s] > 0 {
						denom += partL[s] * float32(math.Exp(float64(partM[s]-mMax)))
					}
				}
			}
			var invDenom float32
			if denom > 0 {
				invDenom = 1.0 / denom
			}
			for d := 0; d < headDim; d++ {
				var acc float32
				if denom > 0 {
					for s := 0; s < numSplits; s++ {
						if partL[s] > 0 {
							scaleS := float32(math.Exp(float64(partM[s] - mMax)))
							acc += partOut[s*headDim+d] * scaleS
						}
					}
					acc *= invDenom
				}
				outIdx := (b*numQHeads+qh)*headDim + d
				if len(gate) >= batchSize*qDim {
					g := DecodeBF16(gate[outIdx])
					sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
					acc *= sig
				}
				out[outIdx] = EncodeBF16(acc)
			}
		}
	}
	return out, nil
}

// BatchedPagedDecodeGraphBuckets owns fixed device buffers and captured CUDA
// Graphs for batched paged FlashDecoding across bucket sizes B in {1,2,4,8,16,32}.
type BatchedPagedDecodeGraphBuckets struct {
	KT            *MoEOpsKernelTable
	Pool          *BatchedPagedKVPool
	Stream        driver.Stream
	MaxBatch      int
	NumQHeads     int
	SlidingWindow int
	Scale         float32

	DKPool      driver.DevicePtr
	DVPool      driver.DevicePtr
	DKNew       driver.DevicePtr
	DVNew       driver.DevicePtr
	DQ          driver.DevicePtr
	DGate       driver.DevicePtr
	DOut        driver.DevicePtr
	DScores     driver.DevicePtr
	DPartialM   driver.DevicePtr
	DPartialL   driver.DevicePtr
	DPartialOut driver.DevicePtr
	DBlockTable driver.DevicePtr
	DSeqLens    driver.DevicePtr

	BucketGraphs map[int]*GraphCaptureController
}

// NewBatchedPagedDecodeGraphBuckets allocates fixed device buffers sized for the
// maximum bucket B=32 and initializes per-bucket GraphCaptureControllers for
// B in {1, 2, 4, 8, 16, 32}.
func NewBatchedPagedDecodeGraphBuckets(
	kt *MoEOpsKernelTable,
	pool *BatchedPagedKVPool,
	stream driver.Stream,
	numQHeads, slidingWindow int,
	scale float32,
) (*BatchedPagedDecodeGraphBuckets, error) {
	if kt == nil || pool == nil {
		return nil, errors.New("NewBatchedPagedDecodeGraphBuckets: nil kernel table or pool")
	}
	if numQHeads <= 0 || numQHeads%pool.NumKVHeads != 0 {
		return nil, errors.New("NewBatchedPagedDecodeGraphBuckets: invalid numQHeads")
	}
	maxBatch := PagedDecodeBucketSizes[len(PagedDecodeBucketSizes)-1]
	qDim := numQHeads * pool.HeadDim
	kvDim := pool.NumKVHeads * pool.HeadDim
	poolElems := len(pool.KPool)

	bg := &BatchedPagedDecodeGraphBuckets{
		KT:            kt,
		Pool:          pool,
		Stream:        stream,
		MaxBatch:      maxBatch,
		NumQHeads:     numQHeads,
		SlidingWindow: slidingWindow,
		Scale:         scale,
		BucketGraphs:  make(map[int]*GraphCaptureController, len(PagedDecodeBucketSizes)),
	}

	var err error
	if bg.DKPool, err = driver.MemAlloc[uint16](poolElems); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DVPool, err = driver.MemAlloc[uint16](poolElems); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DKNew, err = driver.MemAlloc[uint16](maxBatch * kvDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DVNew, err = driver.MemAlloc[uint16](maxBatch * kvDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DQ, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DGate, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DOut, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DScores, err = driver.MemAlloc[float32](maxBatch * numQHeads * pool.MaxSeqLen); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	maxPartials := maxBatch * numQHeads * MaxPagedFlashDecodeSplits
	if bg.DPartialM, err = driver.MemAlloc[float32](maxPartials); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DPartialL, err = driver.MemAlloc[float32](maxPartials); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DPartialOut, err = driver.MemAlloc[float32](maxPartials * pool.HeadDim); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DBlockTable, err = driver.MemAlloc[int32](maxBatch * pool.MaxBlocksPerSeq); err != nil {
		return nil, errors.Join(err, bg.Close())
	}
	if bg.DSeqLens, err = driver.MemAlloc[int32](maxBatch); err != nil {
		return nil, errors.Join(err, bg.Close())
	}

	for _, b := range PagedDecodeBucketSizes {
		stepState, stepErr := NewDeviceStepState(1)
		if stepErr != nil {
			return nil, errors.Join(stepErr, bg.Close())
		}
		if initErr := stepState.InitDeviceBuffers(driverDeviceBackend{}); initErr != nil {
			relErr := stepState.Release()
			return nil, errors.Join(initErr, relErr, bg.Close())
		}
		ctrl, ctrlErr := NewGraphCaptureController(stepState, uintptr(stream), true)
		if ctrlErr != nil {
			relErr := stepState.Release()
			return nil, errors.Join(ctrlErr, relErr, bg.Close())
		}
		bg.BucketGraphs[b] = ctrl
	}

	return bg, nil
}

// SyncPoolsFromHost copies the host-side KPool and VPool into device memory.
func (bg *BatchedPagedDecodeGraphBuckets) SyncPoolsFromHost() error {
	if bg == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.SyncPoolsFromHost: nil receiver")
	}
	if err := bg.DKPool.CopyFromHost(bg.Pool.KPool); err != nil {
		return err
	}
	return bg.DVPool.CopyFromHost(bg.Pool.VPool)
}

// LaunchEagerBucketWithSplitsDeviceOnly launches mk_paged_kv_append_bf16 followed by
// split-KV FlashDecoding (mk_paged_flash_decode_split_kv_bf16 + mk_paged_flash_decode_reduce_bf16)
// eagerly on bg.Stream for batch size bucketB using blockTableStride and numSplits.
func (bg *BatchedPagedDecodeGraphBuckets) LaunchEagerBucketWithSplitsDeviceOnly(bucketB, blockTableStride, numSplits int) error {
	if bg == nil || bg.KT == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.LaunchEagerBucketWithSplitsDeviceOnly: nil receiver")
	}
	if err := LaunchPagedKVAppendBF16(
		bg.KT.PagedKVAppend, bg.Stream,
		bg.DKPool, bg.DVPool, bg.DKNew, bg.DVNew, bg.DBlockTable, bg.DSeqLens,
		bucketB, bg.Pool.BlockSize, blockTableStride, bg.Pool.NumKVHeads, bg.Pool.HeadDim,
	); err != nil {
		return err
	}
	return LaunchPagedFlashDecodeSplitKVBF16(
		bg.KT.PagedFlashDecodeSplitKV, bg.KT.PagedFlashDecodeReduce, bg.Stream,
		bg.DQ, bg.DKPool, bg.DVPool, bg.DPartialM, bg.DPartialL, bg.DPartialOut,
		bg.DGate, bg.DOut, bg.DBlockTable, bg.DSeqLens,
		bucketB, bg.Pool.MaxSeqLen, bg.Pool.BlockSize, blockTableStride,
		bg.NumQHeads, bg.Pool.NumKVHeads, bg.Pool.HeadDim, bg.SlidingWindow, numSplits, bg.Scale,
	)
}

// LaunchEagerUnsplitBucketDeviceOnly launches mk_paged_kv_append_bf16 followed by the
// unsplit reference path (mk_paged_attention_scores_bf16 + mk_paged_attention_output_bf16)
// on bg.Stream for batch size bucketB using blockTableStride.
func (bg *BatchedPagedDecodeGraphBuckets) LaunchEagerUnsplitBucketDeviceOnly(bucketB, blockTableStride int) error {
	if bg == nil || bg.KT == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.LaunchEagerUnsplitBucketDeviceOnly: nil receiver")
	}
	if err := LaunchPagedKVAppendBF16(
		bg.KT.PagedKVAppend, bg.Stream,
		bg.DKPool, bg.DVPool, bg.DKNew, bg.DVNew, bg.DBlockTable, bg.DSeqLens,
		bucketB, bg.Pool.BlockSize, blockTableStride, bg.Pool.NumKVHeads, bg.Pool.HeadDim,
	); err != nil {
		return err
	}
	if err := LaunchPagedAttentionScoresBF16(
		bg.KT.PagedAttentionScores, bg.Stream,
		bg.DQ, bg.DKPool, bg.DScores, bg.DBlockTable, bg.DSeqLens,
		bucketB, bg.Pool.MaxSeqLen, bg.Pool.BlockSize, blockTableStride,
		bg.NumQHeads, bg.Pool.NumKVHeads, bg.Pool.HeadDim, bg.SlidingWindow, bg.Scale,
	); err != nil {
		return err
	}
	return LaunchPagedAttentionOutputBF16(
		bg.KT.PagedAttentionOutput, bg.Stream,
		bg.DScores, bg.DVPool, bg.DGate, bg.DOut, bg.DBlockTable, bg.DSeqLens,
		bucketB, bg.Pool.MaxSeqLen, bg.Pool.BlockSize, blockTableStride,
		bg.NumQHeads, bg.Pool.NumKVHeads, bg.Pool.HeadDim, bg.SlidingWindow,
	)
}

// LaunchEagerBucketDeviceOnly launches the 3 paged FlashDecoding kernels eagerly
// on bg.Stream for batch size bucketB using the specified blockTableStride.
func (bg *BatchedPagedDecodeGraphBuckets) LaunchEagerBucketDeviceOnly(bucketB, blockTableStride int) error {
	if bg == nil || bg.KT == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.LaunchEagerBucketDeviceOnly: nil receiver")
	}
	numSplits := ChoosePagedFlashDecodeSplits(bucketB, bg.Pool.NumKVHeads, bg.Pool.MaxSeqLen, bg.Pool.BlockSize)
	return bg.LaunchEagerBucketWithSplitsDeviceOnly(bucketB, blockTableStride, numSplits)
}

// CaptureAllBuckets captures a CUDA Graph for each bucket B in {1, 2, 4, 8, 16, 32}
// over fixed device pointers (DBlockTable, DSeqLens, DKNew, DVNew, DQ, DGate, DPartial*, DOut).
func (bg *BatchedPagedDecodeGraphBuckets) CaptureAllBuckets() error {
	if bg == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.CaptureAllBuckets: nil receiver")
	}
	// Initialize DSeqLens to 0 and DBlockTable to -1 during capture so the capture
	// step does not mutate live KV blocks.
	initBT := make([]int32, bg.MaxBatch*bg.Pool.MaxBlocksPerSeq)
	for i := range initBT {
		initBT[i] = -1
	}
	initSL := make([]int32, bg.MaxBatch)
	if err := bg.DBlockTable.CopyFromHost(initBT); err != nil {
		return err
	}
	if err := bg.DSeqLens.CopyFromHost(initSL); err != nil {
		return err
	}

	kernelNames := []string{
		"mk_paged_kv_append_bf16",
		"mk_paged_flash_decode_split_kv_bf16",
		"mk_paged_flash_decode_reduce_bf16",
	}
	stride := bg.Pool.MaxBlocksPerSeq
	for _, b := range PagedDecodeBucketSizes {
		bucket := b
		numSplits := ChoosePagedFlashDecodeSplits(bucket, bg.Pool.NumKVHeads, bg.Pool.MaxSeqLen, bg.Pool.BlockSize)
		ctrl := bg.BucketGraphs[bucket]
		if ctrl == nil {
			return fmt.Errorf("BatchedPagedDecodeGraphBuckets.CaptureAllBuckets: missing controller for bucket %d", bucket)
		}
		err := ctrl.ExecuteStep(
			0,
			[]int32{0},
			kernelNames,
			func(captureStream uintptr) error {
				cs := driver.Stream(captureStream)
				if err := LaunchPagedKVAppendBF16(
					bg.KT.PagedKVAppend, cs,
					bg.DKPool, bg.DVPool, bg.DKNew, bg.DVNew, bg.DBlockTable, bg.DSeqLens,
					bucket, bg.Pool.BlockSize, stride, bg.Pool.NumKVHeads, bg.Pool.HeadDim,
				); err != nil {
					return err
				}
				return LaunchPagedFlashDecodeSplitKVBF16(
					bg.KT.PagedFlashDecodeSplitKV, bg.KT.PagedFlashDecodeReduce, cs,
					bg.DQ, bg.DKPool, bg.DVPool, bg.DPartialM, bg.DPartialL, bg.DPartialOut,
					bg.DGate, bg.DOut, bg.DBlockTable, bg.DSeqLens,
					bucket, bg.Pool.MaxSeqLen, bg.Pool.BlockSize, stride,
					bg.NumQHeads, bg.Pool.NumKVHeads, bg.Pool.HeadDim, bg.SlidingWindow, numSplits, bg.Scale,
				)
			},
			nil,
		)
		if err != nil {
			return fmt.Errorf("capture bucket B=%d: %w", bucket, err)
		}
	}
	return nil
}

// StageBucketInputs uploads blockTable ([bucketB, maxBlocksPerSeq]), seqLens ([bucketB]),
// and per-token Q, KNew, VNew, Gate slices for bucketB onto the fixed device buffers.
func (bg *BatchedPagedDecodeGraphBuckets) StageBucketInputs(
	bucketB int,
	blockTable, seqLens []int32,
	qHost, kNewHost, vNewHost, gateHost []uint16,
) error {
	if bg == nil || bg.Pool == nil {
		return errors.New("BatchedPagedDecodeGraphBuckets.StageBucketInputs: nil receiver")
	}
	if len(blockTable) != bucketB*bg.Pool.MaxBlocksPerSeq {
		return fmt.Errorf("StageBucketInputs: len(blockTable)=%d, want %d", len(blockTable), bucketB*bg.Pool.MaxBlocksPerSeq)
	}
	if len(seqLens) != bucketB {
		return fmt.Errorf("StageBucketInputs: len(seqLens)=%d, want %d", len(seqLens), bucketB)
	}
	if err := bg.DBlockTable.CopyFromHostAsync(blockTable, bg.Stream); err != nil {
		return err
	}
	if err := bg.DSeqLens.CopyFromHostAsync(seqLens, bg.Stream); err != nil {
		return err
	}
	if len(qHost) > 0 {
		if err := bg.DQ.CopyFromHostAsync(qHost, bg.Stream); err != nil {
			return err
		}
	}
	if len(kNewHost) > 0 {
		if err := bg.DKNew.CopyFromHostAsync(kNewHost, bg.Stream); err != nil {
			return err
		}
	}
	if len(vNewHost) > 0 {
		if err := bg.DVNew.CopyFromHostAsync(vNewHost, bg.Stream); err != nil {
			return err
		}
	}
	if len(gateHost) > 0 {
		if err := bg.DGate.CopyFromHostAsync(gateHost, bg.Stream); err != nil {
			return err
		}
	}
	return nil
}

// ReplayBucket stages the updated blockTable/seqLens and token inputs on fixed
// device buffers and replays the captured CUDA Graph for bucketB.
func (bg *BatchedPagedDecodeGraphBuckets) ReplayBucket(
	bucketB int,
	blockTable, seqLens []int32,
	qHost, kNewHost, vNewHost, gateHost []uint16,
) error {
	ctrl := bg.BucketGraphs[bucketB]
	if ctrl == nil {
		return fmt.Errorf("BatchedPagedDecodeGraphBuckets.ReplayBucket: uncaptured bucket B=%d", bucketB)
	}
	if err := bg.StageBucketInputs(bucketB, blockTable, seqLens, qHost, kNewHost, vNewHost, gateHost); err != nil {
		return err
	}
	return ctrl.ReplayStepGraph(int32(ctrl.ReplayCount+1), []int32{0}, nil)
}

// ReplayBucketDeviceOnly launches the captured CUgraphExec for bucketB directly on
// bg.Stream assuming device buffers are already populated.
func (bg *BatchedPagedDecodeGraphBuckets) ReplayBucketDeviceOnly(bucketB int) error {
	ctrl := bg.BucketGraphs[bucketB]
	if ctrl == nil || ctrl.State != GraphCaptured {
		return fmt.Errorf("BatchedPagedDecodeGraphBuckets.ReplayBucketDeviceOnly: bucket B=%d not captured", bucketB)
	}
	if err := ctrl.Backend.LaunchGraphExec(ctrl.GraphExec, uintptr(bg.Stream)); err != nil {
		return err
	}
	ctrl.ReplayCount++
	return nil
}

// Close releases all captured bucket graphs and frees all device buffers.
func (bg *BatchedPagedDecodeGraphBuckets) Close() error {
	if bg == nil {
		return nil
	}
	var retErr error
	for b, ctrl := range bg.BucketGraphs {
		if ctrl != nil {
			if err := ctrl.Release(); err != nil {
				retErr = errors.Join(retErr, fmt.Errorf("release bucket %d: %w", b, err))
			}
		}
		delete(bg.BucketGraphs, b)
	}
	ptrs := []*driver.DevicePtr{
		&bg.DKPool, &bg.DVPool, &bg.DKNew, &bg.DVNew,
		&bg.DQ, &bg.DGate, &bg.DOut, &bg.DScores,
		&bg.DPartialM, &bg.DPartialL, &bg.DPartialOut,
		&bg.DBlockTable, &bg.DSeqLens,
	}
	for _, p := range ptrs {
		if *p != 0 {
			if err := p.Free(); err != nil {
				retErr = errors.Join(retErr, err)
			}
			*p = 0
		}
	}
	return retErr
}

// BatchedPagedModelConfig configures a multi-layer MoE transformer model wired
// for end-to-end batched paged decode across B in {1, 2, 4, 8, 16, 32}.
type BatchedPagedModelConfig struct {
	NumLayers       int
	VocabSize       int
	HiddenSize      int
	NumQHeads       int
	NumKVHeads      int
	HeadDim         int
	NumExperts      int
	TopK            int
	MoEInterSize    int
	BlockSize       int
	TotalBlocks     int
	MaxSeqLen       int
	SlidingWindow   int
	RMSNormEps      float32
	RoPETheta       float32
	RouteScale      float32
	RouteNorm       bool
	RouterScoreFunc int
	ActKind         int
}

// BatchedPagedLayerWeightsHost holds host-side BF16/FP32 weights for one transformer layer.
type BatchedPagedLayerWeightsHost struct {
	InputNorm    []uint16
	WQ           []uint16
	WK           []uint16
	WV           []uint16
	WGate        []uint16
	QNorm        []uint16
	KNorm        []uint16
	WO           []uint16
	PostAttnNorm []uint16
	RouterW      []uint16
	ExpertBias   []float32
	ExpertGateW  []uint16
	ExpertUpW    []uint16
	ExpertDownW  []uint16
	SharedGateW  []uint16
	SharedUpW    []uint16
	SharedDownW  []uint16
}

// BatchedPagedModelWeightsHost holds host-side weights for all layers, embedding,
// final RMSNorm, and LM head.
type BatchedPagedModelWeightsHost struct {
	EmbedTable []uint16
	Layers     []BatchedPagedLayerWeightsHost
	FinalNorm  []uint16
	LMHead     []uint16
}

// NewDeterministicBatchedPagedModelWeights generates deterministic non-trivial
// BF16/FP32 weights for testing end-to-end batched paged decode parity.
func NewDeterministicBatchedPagedModelWeights(cfg BatchedPagedModelConfig) *BatchedPagedModelWeightsHost {
	h := cfg.HiddenSize
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	mInter := cfg.MoEInterSize
	nExp := cfg.NumExperts

	fillBF16 := func(n, salt int, scale float32) []uint16 {
		out := make([]uint16, n)
		for i := range out {
			v := float32(((i*13+salt*17)%19)-9) * scale
			out[i] = EncodeBF16(v)
		}
		return out
	}
	fillNorm := func(n, salt int) []uint16 {
		out := make([]uint16, n)
		for i := range out {
			v := 0.875 + float32((i+salt)%5)*0.0625
			out[i] = EncodeBF16(v)
		}
		return out
	}

	w := &BatchedPagedModelWeightsHost{
		EmbedTable: fillBF16(cfg.VocabSize*h, 1, 0.0625),
		Layers:     make([]BatchedPagedLayerWeightsHost, cfg.NumLayers),
		FinalNorm:  fillNorm(h, 99),
		LMHead:     fillBF16(cfg.VocabSize*h, 101, 0.0625),
	}
	for l := 0; l < cfg.NumLayers; l++ {
		base := (l + 1) * 31
		bias := make([]float32, nExp)
		for e := range bias {
			bias[e] = float32(((e*7+l*3)%11)-5) * 0.03125
		}
		w.Layers[l] = BatchedPagedLayerWeightsHost{
			InputNorm:    fillNorm(h, base+1),
			WQ:           fillBF16(qDim*h, base+2, 0.03125),
			WK:           fillBF16(kvDim*h, base+3, 0.03125),
			WV:           fillBF16(kvDim*h, base+4, 0.03125),
			WGate:        fillBF16(qDim*h, base+5, 0.03125),
			QNorm:        fillNorm(cfg.HeadDim, base+6),
			KNorm:        fillNorm(cfg.HeadDim, base+7),
			WO:           fillBF16(h*qDim, base+8, 0.03125),
			PostAttnNorm: fillNorm(h, base+9),
			RouterW:      fillBF16(nExp*h, base+10, 0.0625),
			ExpertBias:   bias,
			ExpertGateW:  fillBF16(nExp*mInter*h, base+11, 0.03125),
			ExpertUpW:    fillBF16(nExp*mInter*h, base+12, 0.03125),
			ExpertDownW:  fillBF16(nExp*h*mInter, base+13, 0.03125),
			SharedGateW:  fillBF16(mInter*h, base+14, 0.03125),
			SharedUpW:    fillBF16(mInter*h, base+15, 0.03125),
			SharedDownW:  fillBF16(h*mInter, base+16, 0.03125),
		}
	}
	return w
}

func hostRMSNormBF16(x, weight []uint16, eps float32) []uint16 {
	n := len(x)
	var sumSq float32
	for i := 0; i < n; i++ {
		v := DecodeBF16(x[i])
		sumSq += v * v
	}
	invRMS := float32(1.0 / math.Sqrt(float64(sumSq/float32(n)+eps)))
	out := make([]uint16, n)
	for i := 0; i < n; i++ {
		v := DecodeBF16(x[i])
		w := float32(1.0)
		if len(weight) == n {
			w = DecodeBF16(weight[i])
		}
		out[i] = EncodeBF16(v * invRMS * w)
	}
	return out
}

func hostQKNormRoPEBF16(vec, normW []uint16, pos, numHeads, headDim int, eps, theta float32) []uint16 {
	out := make([]uint16, numHeads*headDim)
	half := headDim / 2
	for h := 0; h < numHeads; h++ {
		headSlice := vec[h*headDim : (h+1)*headDim]
		normed := hostRMSNormBF16(headSlice, normW, eps)
		dst := out[h*headDim : (h+1)*headDim]
		if pos < 0 {
			copy(dst, normed)
			continue
		}
		for i := 0; i < half; i++ {
			x0 := DecodeBF16(normed[i])
			x1 := DecodeBF16(normed[i+half])
			exp := float64(2*i) / float64(headDim)
			invFreq := float32(math.Pow(float64(theta), -exp))
			angle := float64(float32(pos) * invFreq)
			sinA := float32(math.Sin(angle))
			cosA := float32(math.Cos(angle))
			dst[i] = EncodeBF16(x0*cosA - x1*sinA)
			dst[i+half] = EncodeBF16(x1*cosA + x0*sinA)
		}
	}
	return out
}

func hostActivateBF16(x float32, actKind int) float32 {
	if actKind == 1 {
		if x <= 0 {
			return 0
		}
		return x * x
	}
	return x / float32(1.0+math.Exp(-float64(x)))
}

// SimulateBatchedPagedModelDecodeStep executes one full-model batched paged decode
// step on the host across all layers, MoE routing/experts, and greedy argmax,
// updating each layer's BatchedPagedKVPool in place at blockTableStride.
func SimulateBatchedPagedModelDecodeStep(
	cfg BatchedPagedModelConfig,
	w *BatchedPagedModelWeightsHost,
	layerPools []*BatchedPagedKVPool,
	tokensIn []int32,
	blockTable, seqLens []int32,
	batchSize, blockTableStride int,
) (tokensOut []int32, logitsOut []uint16, err error) {
	if w == nil || len(layerPools) != cfg.NumLayers || len(tokensIn) < batchSize {
		return nil, nil, errors.New("SimulateBatchedPagedModelDecodeStep: invalid inputs")
	}
	h := cfg.HiddenSize
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	mInter := cfg.MoEInterSize
	nExp := cfg.NumExperts
	topK := cfg.TopK
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	hidden := make([]uint16, batchSize*h)
	normed := make([]uint16, batchSize*h)
	for b := 0; b < batchSize; b++ {
		tid := int(tokensIn[b])
		if tid < 0 || tid >= cfg.VocabSize {
			tid = 0
		}
		embRow := w.EmbedTable[tid*h : (tid+1)*h]
		copy(hidden[b*h:(b+1)*h], embRow)
		nRow := hostRMSNormBF16(embRow, w.Layers[0].InputNorm, cfg.RMSNormEps)
		copy(normed[b*h:(b+1)*h], nRow)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lw := &w.Layers[l]
		pool := layerPools[l]

		qAll, err := SimulateTileLinearBF16(normed, lw.WQ, batchSize, h, qDim)
		if err != nil {
			return nil, nil, err
		}
		kNew, err := SimulateTileLinearBF16(normed, lw.WK, batchSize, h, kvDim)
		if err != nil {
			return nil, nil, err
		}
		vNew, err := SimulateTileLinearBF16(normed, lw.WV, batchSize, h, kvDim)
		if err != nil {
			return nil, nil, err
		}
		gAll, err := SimulateTileLinearBF16(normed, lw.WGate, batchSize, h, qDim)
		if err != nil {
			return nil, nil, err
		}

		for b := 0; b < batchSize; b++ {
			pos := int(seqLens[b]) - 1
			qRot := hostQKNormRoPEBF16(qAll[b*qDim:(b+1)*qDim], lw.QNorm, pos, cfg.NumQHeads, cfg.HeadDim, cfg.RMSNormEps, cfg.RoPETheta)
			copy(qAll[b*qDim:(b+1)*qDim], qRot)
			kRot := hostQKNormRoPEBF16(kNew[b*kvDim:(b+1)*kvDim], lw.KNorm, pos, cfg.NumKVHeads, cfg.HeadDim, cfg.RMSNormEps, cfg.RoPETheta)
			copy(kNew[b*kvDim:(b+1)*kvDim], kRot)
		}

		if err := SimulatePagedKVAppendBF16(
			pool.KPool, pool.VPool, kNew, vNew,
			blockTable, seqLens,
			batchSize, cfg.BlockSize, blockTableStride, cfg.NumKVHeads, cfg.HeadDim,
		); err != nil {
			return nil, nil, err
		}

		attnOut, err := SimulatePagedAttentionDecodeBF16(
			qAll, pool.KPool, pool.VPool, gAll,
			blockTable, seqLens,
			batchSize, cfg.MaxSeqLen, cfg.BlockSize, blockTableStride,
			cfg.NumQHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.SlidingWindow, scale,
		)
		if err != nil {
			return nil, nil, err
		}

		projOut, err := SimulateTileLinearBF16(attnOut, lw.WO, batchSize, qDim, h)
		if err != nil {
			return nil, nil, err
		}

		for b := 0; b < batchSize; b++ {
			for d := 0; d < h; d++ {
				sum := DecodeBF16(hidden[b*h+d]) + DecodeBF16(projOut[b*h+d])
				hidden[b*h+d] = EncodeBF16(sum)
			}
			nRow := hostRMSNormBF16(hidden[b*h:(b+1)*h], lw.PostAttnNorm, cfg.RMSNormEps)
			copy(normed[b*h:(b+1)*h], nRow)
		}

		routerLogits, err := SimulateTileLinearBF16(normed, lw.RouterW, batchSize, h, nExp)
		if err != nil {
			return nil, nil, err
		}

		topIndices := make([]int32, batchSize*topK)
		topWeights := make([]float32, batchSize*topK)
		for b := 0; b < batchSize; b++ {
			rRow := routerLogits[b*nExp : (b+1)*nExp]
			probs := make([]float32, nExp)
			sel := make([]float32, nExp)
			if cfg.RouterScoreFunc == 1 {
				for e := 0; e < nExp; e++ {
					v := DecodeBF16(rRow[e])
					p := float32(1.0 / (1.0 + math.Exp(-float64(v))))
					probs[e] = p
					sel[e] = p + lw.ExpertBias[e]
				}
			} else {
				maxV := float32(-math.MaxFloat32)
				for e := 0; e < nExp; e++ {
					v := DecodeBF16(rRow[e])
					if v > maxV {
						maxV = v
					}
				}
				var sumExp float32
				for e := 0; e < nExp; e++ {
					sumExp += float32(math.Exp(float64(DecodeBF16(rRow[e]) - maxV)))
				}
				for e := 0; e < nExp; e++ {
					p := float32(math.Exp(float64(DecodeBF16(rRow[e])-maxV))) / sumExp
					probs[e] = p
					sel[e] = p + lw.ExpertBias[e]
				}
			}
			used := make([]bool, nExp)
			var wSum float32
			for k := 0; k < topK; k++ {
				bestE := -1
				bestS := float32(-math.MaxFloat32)
				for e := 0; e < nExp; e++ {
					if !used[e] && sel[e] > bestS {
						bestS = sel[e]
						bestE = e
					}
				}
				used[bestE] = true
				topIndices[b*topK+k] = int32(bestE)
				topWeights[b*topK+k] = probs[bestE]
				wSum += probs[bestE]
			}
			for k := 0; k < topK; k++ {
				wVal := topWeights[b*topK+k]
				if cfg.RouteNorm && wSum > 0 {
					wVal /= wSum
				}
				topWeights[b*topK+k] = wVal * cfg.RouteScale
			}
		}

		routedOut := make([]uint16, batchSize*topK*h)
		for b := 0; b < batchSize; b++ {
			xRow := normed[b*h : (b+1)*h]
			for k := 0; k < topK; k++ {
				eid := int(topIndices[b*topK+k])
				gW := lw.ExpertGateW[eid*mInter*h : (eid+1)*mInter*h]
				uW := lw.ExpertUpW[eid*mInter*h : (eid+1)*mInter*h]
				dW := lw.ExpertDownW[eid*h*mInter : (eid+1)*h*mInter]
				inter := make([]uint16, mInter)
				for m := 0; m < mInter; m++ {
					var gAcc, uAcc float32
					for c := 0; c < h; c++ {
						xv := DecodeBF16(xRow[c])
						gAcc += xv * DecodeBF16(gW[m*h+c])
						uAcc += xv * DecodeBF16(uW[m*h+c])
					}
					inter[m] = EncodeBF16(hostActivateBF16(gAcc, cfg.ActKind) * uAcc)
				}
				slotOut := routedOut[(b*topK+k)*h : (b*topK+k+1)*h]
				for d := 0; d < h; d++ {
					var dAcc float32
					for m := 0; m < mInter; m++ {
						dAcc += DecodeBF16(inter[m]) * DecodeBF16(dW[d*mInter+m])
					}
					slotOut[d] = EncodeBF16(dAcc)
				}
			}
		}

		sharedInter := make([]uint16, batchSize*mInter)
		for b := 0; b < batchSize; b++ {
			xRow := normed[b*h : (b+1)*h]
			for m := 0; m < mInter; m++ {
				var gAcc, uAcc float32
				for c := 0; c < h; c++ {
					xv := DecodeBF16(xRow[c])
					gAcc += xv * DecodeBF16(lw.SharedGateW[m*h+c])
					uAcc += xv * DecodeBF16(lw.SharedUpW[m*h+c])
				}
				sharedInter[b*mInter+m] = EncodeBF16(hostActivateBF16(gAcc, cfg.ActKind) * uAcc)
			}
		}
		sharedOut, err := SimulateTileLinearBF16(sharedInter, lw.SharedDownW, batchSize, mInter, h)
		if err != nil {
			return nil, nil, err
		}

		mlpOut, err := SimulateMoECombineTokens(routedOut, sharedOut, topWeights, topIndices, batchSize, topK, h, nExp)
		if err != nil {
			return nil, nil, err
		}

		nextNorm := w.FinalNorm
		if l+1 < cfg.NumLayers {
			nextNorm = w.Layers[l+1].InputNorm
		}
		for b := 0; b < batchSize; b++ {
			for d := 0; d < h; d++ {
				sum := DecodeBF16(hidden[b*h+d]) + DecodeBF16(mlpOut[b*h+d])
				hidden[b*h+d] = EncodeBF16(sum)
			}
			nRow := hostRMSNormBF16(hidden[b*h:(b+1)*h], nextNorm, cfg.RMSNormEps)
			copy(normed[b*h:(b+1)*h], nRow)
		}
	}

	logitsOut, err = SimulateTileLinearBF16(normed, w.LMHead, batchSize, h, cfg.VocabSize)
	if err != nil {
		return nil, nil, err
	}

	tokensOut = make([]int32, batchSize)
	for b := 0; b < batchSize; b++ {
		row := logitsOut[b*cfg.VocabSize : (b+1)*cfg.VocabSize]
		bestV := float32(-math.MaxFloat32)
		bestI := int32(0)
		for i := 0; i < cfg.VocabSize; i++ {
			v := DecodeBF16(row[i])
			if v > bestV {
				bestV = v
				bestI = int32(i)
			}
		}
		tokensOut[b] = bestI
	}
	return tokensOut, logitsOut, nil
}

// BatchedPagedLayerDevice holds per-layer device weight and paged KV pool pointers.
type BatchedPagedLayerDevice struct {
	DInputNorm    driver.DevicePtr
	DWQ           driver.DevicePtr
	DWK           driver.DevicePtr
	DWV           driver.DevicePtr
	DWGate        driver.DevicePtr
	DQNorm        driver.DevicePtr
	DKNorm        driver.DevicePtr
	DWO           driver.DevicePtr
	DPostAttnNorm driver.DevicePtr
	DRouterW      driver.DevicePtr
	DExpertBias   driver.DevicePtr
	DExpertGateW  driver.DevicePtr
	DExpertUpW    driver.DevicePtr
	DExpertDownW  driver.DevicePtr
	DSharedGateW  driver.DevicePtr
	DSharedUpW    driver.DevicePtr
	DSharedDownW  driver.DevicePtr
	DKPool        driver.DevicePtr
	DVPool        driver.DevicePtr
	Pool          *BatchedPagedKVPool
}

// BatchedPagedModelDecoder executes full-model multi-layer MoE batched paged decode
// steps across bucket sizes B in {1, 2, 4, 8, 16, 32}, wired to per-layer
// BatchedPagedKVPool (*cudakv.PagedCache) and per-bucket captured CUDA Graphs.
type BatchedPagedModelDecoder struct {
	Cfg      BatchedPagedModelConfig
	KT       *MoEOpsKernelTable
	Stream   driver.Stream
	MaxBatch int

	DEmbedTable driver.DevicePtr
	DFinalNorm  driver.DevicePtr
	DLMHead     driver.DevicePtr
	Layers      []BatchedPagedLayerDevice

	DTokensIn      driver.DevicePtr
	DTokensOut     driver.DevicePtr
	DBlockTable    driver.DevicePtr
	DSeqLens       driver.DevicePtr
	DHidden        driver.DevicePtr
	DNormOut       driver.DevicePtr
	DQ             driver.DevicePtr
	DKNew          driver.DevicePtr
	DVNew          driver.DevicePtr
	DGate          driver.DevicePtr
	DScores        driver.DevicePtr
	DPartialM      driver.DevicePtr
	DPartialL      driver.DevicePtr
	DPartialOut    driver.DevicePtr
	DAttnOut       driver.DevicePtr
	DProjOut       driver.DevicePtr
	DRouterLogits  driver.DevicePtr
	DTopIndices    driver.DevicePtr
	DTopWeights    driver.DevicePtr
	DExpertOffsets driver.DevicePtr
	DSortedTokens  driver.DevicePtr
	DSortedSlots   driver.DevicePtr
	DRoutedInter   driver.DevicePtr
	DRoutedOut     driver.DevicePtr
	DSharedInter   driver.DevicePtr
	DSharedOut     driver.DevicePtr
	DMLPOut        driver.DevicePtr
	DLogits        driver.DevicePtr
	DFault         driver.DevicePtr

	BucketGraphs map[int]*GraphCaptureController
}

// NewBatchedPagedModelDecoder allocates per-layer BatchedPagedKVPools, uploads
// model weights to the GPU, and prepares per-bucket GraphCaptureControllers for
// B in {1, 2, 4, 8, 16, 32}.
func NewBatchedPagedModelDecoder(
	cfg BatchedPagedModelConfig,
	w *BatchedPagedModelWeightsHost,
	kt *MoEOpsKernelTable,
	stream driver.Stream,
) (*BatchedPagedModelDecoder, error) {
	if kt == nil || w == nil || cfg.NumLayers <= 0 || len(w.Layers) != cfg.NumLayers {
		return nil, errors.New("NewBatchedPagedModelDecoder: invalid config or weights")
	}
	maxBatch := PagedDecodeBucketSizes[len(PagedDecodeBucketSizes)-1]
	h := cfg.HiddenSize
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	mInter := cfg.MoEInterSize
	nExp := cfg.NumExperts
	topK := cfg.TopK

	dec := &BatchedPagedModelDecoder{
		Cfg:          cfg,
		KT:           kt,
		Stream:       stream,
		MaxBatch:     maxBatch,
		Layers:       make([]BatchedPagedLayerDevice, cfg.NumLayers),
		BucketGraphs: make(map[int]*GraphCaptureController, len(PagedDecodeBucketSizes)),
	}

	uploadU16 := func(dst *driver.DevicePtr, src []uint16) error {
		p, err := driver.MemAlloc[uint16](len(src))
		if err != nil {
			return err
		}
		*dst = p
		return p.CopyFromHost(src)
	}
	uploadF32 := func(dst *driver.DevicePtr, src []float32) error {
		p, err := driver.MemAlloc[float32](len(src))
		if err != nil {
			return err
		}
		*dst = p
		return p.CopyFromHost(src)
	}

	if err := uploadU16(&dec.DEmbedTable, w.EmbedTable); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if err := uploadU16(&dec.DFinalNorm, w.FinalNorm); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if err := uploadU16(&dec.DLMHead, w.LMHead); err != nil {
		return nil, errors.Join(err, dec.Close())
	}

	for l := 0; l < cfg.NumLayers; l++ {
		pool, err := NewBatchedPagedKVPool(cfg.NumKVHeads, cfg.HeadDim, cfg.BlockSize, cfg.TotalBlocks, cfg.MaxSeqLen)
		if err != nil {
			return nil, errors.Join(err, dec.Close())
		}
		dec.Layers[l].Pool = pool
		lw := &w.Layers[l]
		ld := &dec.Layers[l]
		u16Pairs := []struct {
			dst *driver.DevicePtr
			src []uint16
		}{
			{&ld.DInputNorm, lw.InputNorm},
			{&ld.DWQ, lw.WQ},
			{&ld.DWK, lw.WK},
			{&ld.DWV, lw.WV},
			{&ld.DWGate, lw.WGate},
			{&ld.DQNorm, lw.QNorm},
			{&ld.DKNorm, lw.KNorm},
			{&ld.DWO, lw.WO},
			{&ld.DPostAttnNorm, lw.PostAttnNorm},
			{&ld.DRouterW, lw.RouterW},
			{&ld.DExpertGateW, lw.ExpertGateW},
			{&ld.DExpertUpW, lw.ExpertUpW},
			{&ld.DExpertDownW, lw.ExpertDownW},
			{&ld.DSharedGateW, lw.SharedGateW},
			{&ld.DSharedUpW, lw.SharedUpW},
			{&ld.DSharedDownW, lw.SharedDownW},
		}
		for _, pair := range u16Pairs {
			if err := uploadU16(pair.dst, pair.src); err != nil {
				return nil, errors.Join(err, dec.Close())
			}
		}
		if err := uploadF32(&ld.DExpertBias, lw.ExpertBias); err != nil {
			return nil, errors.Join(err, dec.Close())
		}
		if ld.DKPool, err = driver.MemAlloc[uint16](len(pool.KPool)); err != nil {
			return nil, errors.Join(err, dec.Close())
		}
		if ld.DVPool, err = driver.MemAlloc[uint16](len(pool.VPool)); err != nil {
			return nil, errors.Join(err, dec.Close())
		}
	}

	maxBlocksPerSeq := dec.Layers[0].Pool.MaxBlocksPerSeq
	var err error
	if dec.DTokensIn, err = driver.MemAlloc[int32](maxBatch); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DTokensOut, err = driver.MemAlloc[int32](maxBatch); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DBlockTable, err = driver.MemAlloc[int32](maxBatch * maxBlocksPerSeq); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DSeqLens, err = driver.MemAlloc[int32](maxBatch); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DHidden, err = driver.MemAlloc[uint16](maxBatch * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DNormOut, err = driver.MemAlloc[uint16](maxBatch * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DQ, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DKNew, err = driver.MemAlloc[uint16](maxBatch * kvDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DVNew, err = driver.MemAlloc[uint16](maxBatch * kvDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DGate, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DScores, err = driver.MemAlloc[float32](maxBatch * cfg.NumQHeads * cfg.MaxSeqLen); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	maxPartials := maxBatch * cfg.NumQHeads * MaxPagedFlashDecodeSplits
	if dec.DPartialM, err = driver.MemAlloc[float32](maxPartials); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DPartialL, err = driver.MemAlloc[float32](maxPartials); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DPartialOut, err = driver.MemAlloc[float32](maxPartials * cfg.HeadDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DAttnOut, err = driver.MemAlloc[uint16](maxBatch * qDim); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DProjOut, err = driver.MemAlloc[uint16](maxBatch * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DRouterLogits, err = driver.MemAlloc[uint16](maxBatch * nExp); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DTopIndices, err = driver.MemAlloc[int32](maxBatch * topK); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DTopWeights, err = driver.MemAlloc[float32](maxBatch * topK); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DExpertOffsets, err = driver.MemAlloc[int32](nExp + 1); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DSortedTokens, err = driver.MemAlloc[int32](maxBatch * topK); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DSortedSlots, err = driver.MemAlloc[int32](maxBatch * topK); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DRoutedInter, err = driver.MemAlloc[uint16](maxBatch * topK * mInter); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DRoutedOut, err = driver.MemAlloc[uint16](maxBatch * topK * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DSharedInter, err = driver.MemAlloc[uint16](maxBatch * mInter); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DSharedOut, err = driver.MemAlloc[uint16](maxBatch * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DMLPOut, err = driver.MemAlloc[uint16](maxBatch * h); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DLogits, err = driver.MemAlloc[uint16](maxBatch * cfg.VocabSize); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if dec.DFault, err = driver.MemAlloc[int32](1); err != nil {
		return nil, errors.Join(err, dec.Close())
	}
	if err := dec.DFault.CopyFromHost([]int32{0}); err != nil {
		return nil, errors.Join(err, dec.Close())
	}

	for _, b := range PagedDecodeBucketSizes {
		stepState, stepErr := NewDeviceStepState(1)
		if stepErr != nil {
			return nil, errors.Join(stepErr, dec.Close())
		}
		if initErr := stepState.InitDeviceBuffers(driverDeviceBackend{}); initErr != nil {
			relErr := stepState.Release()
			return nil, errors.Join(initErr, relErr, dec.Close())
		}
		ctrl, ctrlErr := NewGraphCaptureController(stepState, uintptr(stream), true)
		if ctrlErr != nil {
			relErr := stepState.Release()
			return nil, errors.Join(ctrlErr, relErr, dec.Close())
		}
		dec.BucketGraphs[b] = ctrl
	}

	return dec, nil
}

// SyncAllLayerPoolsFromHost uploads every layer's KPool and VPool from host to device.
func (dec *BatchedPagedModelDecoder) SyncAllLayerPoolsFromHost() error {
	if dec == nil {
		return errors.New("BatchedPagedModelDecoder.SyncAllLayerPoolsFromHost: nil decoder")
	}
	for l := range dec.Layers {
		ld := &dec.Layers[l]
		if err := ld.DKPool.CopyFromHost(ld.Pool.KPool); err != nil {
			return err
		}
		if err := ld.DVPool.CopyFromHost(ld.Pool.VPool); err != nil {
			return err
		}
	}
	return nil
}

// LaunchModelStepOnStream launches the complete multi-layer MoE transformer decode
// step on s for bucketB sequences using blockTableStride.
func (dec *BatchedPagedModelDecoder) LaunchModelStepOnStream(s driver.Stream, bucketB, blockTableStride int) error {
	if dec == nil || dec.KT == nil {
		return errors.New("BatchedPagedModelDecoder.LaunchModelStepOnStream: nil decoder")
	}
	cfg := dec.Cfg
	h := cfg.HiddenSize
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	mInter := cfg.MoEInterSize
	nExp := cfg.NumExperts
	topK := cfg.TopK
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	if err := LaunchBatchedEmbedNormBF16(
		dec.KT.BatchedEmbedNorm, s,
		dec.DEmbedTable, dec.DTokensIn, dec.Layers[0].DInputNorm,
		dec.DHidden, dec.DNormOut,
		bucketB, h, cfg.RMSNormEps,
	); err != nil {
		return err
	}

	for l := 0; l < cfg.NumLayers; l++ {
		ld := &dec.Layers[l]
		if err := LaunchMMALinear4BF16(
			dec.KT.MMALinear4, s,
			dec.DNormOut,
			ld.DWQ, dec.DQ, qDim,
			ld.DWK, dec.DKNew, kvDim,
			ld.DWV, dec.DVNew, kvDim,
			ld.DWGate, dec.DGate, qDim,
			bucketB, h,
		); err != nil {
			return err
		}
		if err := LaunchBatchedQKNormRoPEBF16(
			dec.KT.BatchedQKNormRoPE, s,
			dec.DQ, dec.DKNew, ld.DQNorm, ld.DKNorm, dec.DSeqLens,
			bucketB, cfg.NumQHeads, cfg.NumKVHeads, cfg.HeadDim,
			cfg.RMSNormEps, cfg.RoPETheta,
		); err != nil {
			return err
		}
		if err := LaunchPagedKVAppendBF16(
			dec.KT.PagedKVAppend, s,
			ld.DKPool, ld.DVPool, dec.DKNew, dec.DVNew, dec.DBlockTable, dec.DSeqLens,
			bucketB, cfg.BlockSize, blockTableStride, cfg.NumKVHeads, cfg.HeadDim,
		); err != nil {
			return err
		}
		numSplits := ChoosePagedFlashDecodeSplits(bucketB, cfg.NumKVHeads, cfg.MaxSeqLen, cfg.BlockSize)
		if err := LaunchPagedFlashDecodeSplitKVBF16(
			dec.KT.PagedFlashDecodeSplitKV, dec.KT.PagedFlashDecodeReduce, s,
			dec.DQ, ld.DKPool, ld.DVPool, dec.DPartialM, dec.DPartialL, dec.DPartialOut,
			dec.DGate, dec.DAttnOut, dec.DBlockTable, dec.DSeqLens,
			bucketB, cfg.MaxSeqLen, cfg.BlockSize, blockTableStride,
			cfg.NumQHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.SlidingWindow, numSplits, scale,
		); err != nil {
			return err
		}
		if err := LaunchMMALinearBF16(
			dec.KT.MMALinear64, dec.KT.MMALinear128, s,
			dec.DAttnOut, ld.DWO, dec.DProjOut,
			bucketB, qDim, h,
		); err != nil {
			return err
		}
		if err := LaunchBatchedAddNormBF16(
			dec.KT.BatchedAddNorm, s,
			dec.DHidden, dec.DProjOut, ld.DPostAttnNorm, dec.DNormOut, 0,
			bucketB, h, cfg.RMSNormEps,
		); err != nil {
			return err
		}
		if err := LaunchMMALinearBF16(
			dec.KT.MMALinear64, dec.KT.MMALinear128, s,
			dec.DNormOut, ld.DRouterW, dec.DRouterLogits,
			bucketB, h, nExp,
		); err != nil {
			return err
		}
		if err := LaunchMoERouteTokens(
			dec.KT.MoERouteTokens, s,
			dec.DRouterLogits, ld.DExpertBias, 0, dec.DTopIndices, dec.DTopWeights,
			bucketB, nExp, topK, cfg.RouterScoreFunc|0x100, cfg.RouteNorm, cfg.RouteScale, dec.DFault,
		); err != nil {
			return err
		}
		if err := LaunchMoEBucketRoutes(
			dec.KT.MoEBucketRoutes, s,
			dec.DTopIndices, dec.DExpertOffsets, dec.DSortedTokens, dec.DSortedSlots,
			bucketB, topK, nExp,
		); err != nil {
			return err
		}
		if err := LaunchMMARoutedGateUpBF16(
			dec.KT.MMARoutedGateUp, s,
			dec.DNormOut, ld.DExpertGateW, ld.DExpertUpW,
			dec.DExpertOffsets, dec.DSortedTokens, dec.DSortedSlots, dec.DRoutedInter,
			bucketB, topK, nExp, h, mInter, cfg.ActKind,
		); err != nil {
			return err
		}
		if err := LaunchMMARoutedDownBF16(
			dec.KT.MMARoutedDown, s,
			dec.DRoutedInter, ld.DExpertDownW,
			dec.DExpertOffsets, dec.DSortedSlots, dec.DRoutedOut,
			bucketB, topK, nExp, mInter, h,
		); err != nil {
			return err
		}
		if err := LaunchMMAGateUpBF16(
			dec.KT.MMAGateUp, s,
			dec.DNormOut, ld.DSharedGateW, ld.DSharedUpW, dec.DSharedInter,
			bucketB, h, mInter, cfg.ActKind,
		); err != nil {
			return err
		}
		if err := LaunchMMALinearBF16(
			dec.KT.MMALinear64, dec.KT.MMALinear128, s,
			dec.DSharedInter, ld.DSharedDownW, dec.DSharedOut,
			bucketB, mInter, h,
		); err != nil {
			return err
		}
		if err := LaunchMoECombineTokens(
			dec.KT.MoECombineTokens, s,
			dec.DRoutedOut, dec.DSharedOut, dec.DTopWeights, dec.DTopIndices, dec.DMLPOut,
			bucketB, topK, h, nExp, dec.DFault,
		); err != nil {
			return err
		}
		nextNorm := dec.DFinalNorm
		if l+1 < cfg.NumLayers {
			nextNorm = dec.Layers[l+1].DInputNorm
		}
		if err := LaunchBatchedAddNormBF16(
			dec.KT.BatchedAddNorm, s,
			dec.DHidden, dec.DMLPOut, nextNorm, dec.DNormOut, 0,
			bucketB, h, cfg.RMSNormEps,
		); err != nil {
			return err
		}
	}

	if err := LaunchMMALinearBF16(
		dec.KT.MMALinear64, dec.KT.MMALinear128, s,
		dec.DNormOut, dec.DLMHead, dec.DLogits,
		bucketB, h, cfg.VocabSize,
	); err != nil {
		return err
	}
	return LaunchBatchedArgmaxBF16(
		dec.KT.BatchedArgmax, s,
		dec.DLogits, dec.DTokensOut,
		bucketB, cfg.VocabSize,
	)
}

// CaptureAllBuckets captures a full-model CUDA Graph for every bucket B in {1, 2, 4, 8, 16, 32}.
func (dec *BatchedPagedModelDecoder) CaptureAllBuckets() error {
	if dec == nil || len(dec.Layers) == 0 {
		return errors.New("BatchedPagedModelDecoder.CaptureAllBuckets: nil decoder")
	}
	stride := dec.Layers[0].Pool.MaxBlocksPerSeq
	initBT := make([]int32, dec.MaxBatch*stride)
	for i := range initBT {
		initBT[i] = -1
	}
	initZeros := make([]int32, dec.MaxBatch)
	if err := dec.DBlockTable.CopyFromHost(initBT); err != nil {
		return err
	}
	if err := dec.DSeqLens.CopyFromHost(initZeros); err != nil {
		return err
	}
	if err := dec.DTokensIn.CopyFromHost(initZeros); err != nil {
		return err
	}

	kernelNames := []string{
		"mk_batched_embed_norm_bf16",
		"mk_mma_linear4_bf16",
		"mk_batched_qk_norm_rope_bf16",
		"mk_paged_kv_append_bf16",
		"mk_paged_flash_decode_split_kv_bf16",
		"mk_paged_flash_decode_reduce_bf16",
		"mk_mma_linear64_bf16",
		"mk_batched_add_norm_bf16",
		"mk_moe_route_tokens",
		"mk_moe_bucket_routes",
		"mk_mma_routed_gate_up_bf16",
		"mk_mma_routed_down_bf16",
		"mk_mma_gate_up_bf16",
		"mk_moe_combine_tokens",
		"mk_batched_argmax_bf16",
	}

	for _, b := range PagedDecodeBucketSizes {
		bucket := b
		ctrl := dec.BucketGraphs[bucket]
		if ctrl == nil {
			return fmt.Errorf("BatchedPagedModelDecoder.CaptureAllBuckets: missing controller for B=%d", bucket)
		}
		err := ctrl.ExecuteStep(
			0,
			[]int32{0},
			kernelNames,
			func(captureStream uintptr) error {
				return dec.LaunchModelStepOnStream(driver.Stream(captureStream), bucket, stride)
			},
			nil,
		)
		if err != nil {
			return fmt.Errorf("capture model bucket B=%d: %w", bucket, err)
		}
	}
	return nil
}

// StageBucketInputs uploads tokensIn ([bucketB]), blockTable ([bucketB * maxBlocksPerSeq]),
// and seqLens ([bucketB]) onto the fixed device buffers.
func (dec *BatchedPagedModelDecoder) StageBucketInputs(bucketB int, tokensIn, blockTable, seqLens []int32) error {
	if dec == nil || len(dec.Layers) == 0 {
		return errors.New("BatchedPagedModelDecoder.StageBucketInputs: nil decoder")
	}
	stride := dec.Layers[0].Pool.MaxBlocksPerSeq
	if len(tokensIn) != bucketB || len(seqLens) != bucketB || len(blockTable) != bucketB*stride {
		return fmt.Errorf("BatchedPagedModelDecoder.StageBucketInputs: slice length mismatch for bucket B=%d", bucketB)
	}
	if err := dec.DTokensIn.CopyFromHostAsync(tokensIn, dec.Stream); err != nil {
		return err
	}
	if err := dec.DBlockTable.CopyFromHostAsync(blockTable, dec.Stream); err != nil {
		return err
	}
	return dec.DSeqLens.CopyFromHostAsync(seqLens, dec.Stream)
}

// ReplayBucket stages inputs and replays the captured full-model CUDA Graph for bucketB,
// returning the [bucketB] greedy next-token IDs.
func (dec *BatchedPagedModelDecoder) ReplayBucket(bucketB int, tokensIn, blockTable, seqLens []int32) ([]int32, error) {
	ctrl := dec.BucketGraphs[bucketB]
	if ctrl == nil {
		return nil, fmt.Errorf("BatchedPagedModelDecoder.ReplayBucket: uncaptured bucket B=%d", bucketB)
	}
	if err := dec.StageBucketInputs(bucketB, tokensIn, blockTable, seqLens); err != nil {
		return nil, err
	}
	if err := ctrl.ReplayStepGraph(int32(ctrl.ReplayCount+1), []int32{0}, nil); err != nil {
		return nil, err
	}
	if err := dec.Stream.Synchronize(); err != nil {
		return nil, err
	}
	out := make([]int32, dec.MaxBatch)
	if err := dec.DTokensOut.CopyToHost(out); err != nil {
		return nil, err
	}
	return out[:bucketB], nil
}

// ReplayBucketDeviceOnly launches the captured CUgraphExec for bucketB directly on dec.Stream.
func (dec *BatchedPagedModelDecoder) ReplayBucketDeviceOnly(bucketB int) error {
	ctrl := dec.BucketGraphs[bucketB]
	if ctrl == nil || ctrl.State != GraphCaptured {
		return fmt.Errorf("BatchedPagedModelDecoder.ReplayBucketDeviceOnly: bucket B=%d not captured", bucketB)
	}
	if err := ctrl.Backend.LaunchGraphExec(ctrl.GraphExec, uintptr(dec.Stream)); err != nil {
		return err
	}
	ctrl.ReplayCount++
	return nil
}

// Close releases all captured bucket graphs, per-layer cudakv.PagedCaches, and device buffers.
func (dec *BatchedPagedModelDecoder) Close() error {
	if dec == nil {
		return nil
	}
	var retErr error
	for b, ctrl := range dec.BucketGraphs {
		if ctrl != nil {
			if err := ctrl.Release(); err != nil {
				retErr = errors.Join(retErr, fmt.Errorf("release model bucket %d: %w", b, err))
			}
		}
		delete(dec.BucketGraphs, b)
	}
	for i := range dec.Layers {
		ld := &dec.Layers[i]
		if ld.Pool != nil {
			if err := ld.Pool.Close(); err != nil {
				retErr = errors.Join(retErr, err)
			}
			ld.Pool = nil
		}
		lPtrs := []*driver.DevicePtr{
			&ld.DInputNorm, &ld.DWQ, &ld.DWK, &ld.DWV, &ld.DWGate,
			&ld.DQNorm, &ld.DKNorm, &ld.DWO, &ld.DPostAttnNorm,
			&ld.DRouterW, &ld.DExpertBias,
			&ld.DExpertGateW, &ld.DExpertUpW, &ld.DExpertDownW,
			&ld.DSharedGateW, &ld.DSharedUpW, &ld.DSharedDownW,
			&ld.DKPool, &ld.DVPool,
		}
		for _, p := range lPtrs {
			if *p != 0 {
				if err := p.Free(); err != nil {
					retErr = errors.Join(retErr, err)
				}
				*p = 0
			}
		}
	}
	ptrs := []*driver.DevicePtr{
		&dec.DEmbedTable, &dec.DFinalNorm, &dec.DLMHead,
		&dec.DTokensIn, &dec.DTokensOut, &dec.DBlockTable, &dec.DSeqLens,
		&dec.DHidden, &dec.DNormOut, &dec.DQ, &dec.DKNew, &dec.DVNew,
		&dec.DGate, &dec.DScores, &dec.DPartialM, &dec.DPartialL, &dec.DPartialOut,
		&dec.DAttnOut, &dec.DProjOut,
		&dec.DRouterLogits, &dec.DTopIndices, &dec.DTopWeights,
		&dec.DExpertOffsets, &dec.DSortedTokens, &dec.DSortedSlots,
		&dec.DRoutedInter, &dec.DRoutedOut, &dec.DSharedInter, &dec.DSharedOut,
		&dec.DMLPOut, &dec.DLogits, &dec.DFault,
	}
	for _, p := range ptrs {
		if *p != 0 {
			if err := p.Free(); err != nil {
				retErr = errors.Join(retErr, err)
			}
			*p = 0
		}
	}
	return retErr
}
