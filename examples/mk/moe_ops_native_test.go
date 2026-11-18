package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestNativeMoEOpsKernelsAndPipelines(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	logNVCCVersion(t)

	dev, owner := cudatest.RequireOwned(context.Background(), t)
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	t.Logf("GPU device: %s (compute capability sm_%d%d)", name, major, minor)

	var modCleaner compiledModuleCleaner
	moeCM, err := cudatest.CompileSource(MoEOpsKernelsCUSource(), major, minor)
	if err != nil {
		t.Fatalf("CompileSource(moe_ops.cu) for sm_%d%d failed: %v", major, minor, ReleaseErrorCloser(err))
	}
	t.Cleanup(func() {
		if closeErr := modCleaner.Close(moeCM); closeErr != nil {
			t.Errorf("close moeCM: %v", closeErr)
		}
	})

	moeImage, err := extractCompiledModuleBytes(moeCM)
	if err != nil {
		t.Fatalf("extractCompiledModuleBytes(moe_ops.cu): %v", err)
	}

	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if stream != nil {
		owner.DeferStream(stream)
	}
	if err != nil {
		t.Fatalf("NewStreamWithFlags: %v", err)
	}
	rawStream := stream.Raw()

	err = dev.WithContext(func() (retErr error) {
		modMoE, loadErr := driver.ModuleLoadData(moeImage)
		if loadErr != nil {
			return fmt.Errorf("ModuleLoadData(moe_ops.cu): %w", loadErr)
		}
		defer func() {
			if closeErr := modMoE.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close moe_ops module: %w", closeErr))
			}
		}()

		kt, err := ResolveMoEOpsKernelTable(modMoE)
		if err != nil {
			return err
		}

		if err := verifyNativeTileAndMMALinear(t, kt, rawStream); err != nil {
			return err
		}
		if err := verifyNativeMoEPipeline(t, kt, rawStream); err != nil {
			return err
		}
		if err := verifyNativeAttentionPrefillTC(t, kt, rawStream); err != nil {
			return err
		}
		if err := verifyNativeFusedDecodeAndGraphReplay(t, kt, rawStream); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		t.Fatalf("native MoE ops GPU execution failed: %v", err)
	}
}

func verifyNativeTileAndMMALinear(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		m = 128
		k = 64
		n = 64
	)
	xHost := make([]uint16, m*k)
	wHost := make([]uint16, n*k)
	for i := range xHost {
		xHost[i] = EncodeBF16(float32((i%7)-3) * 0.25)
	}
	for i := range wHost {
		wHost[i] = EncodeBF16(float32((i%5)-2) * 0.125)
	}
	wantOut, err := SimulateTileLinearBF16(xHost, wHost, m, k, n)
	if err != nil {
		return err
	}

	dX, err := driver.MemAlloc[uint16](len(xHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dX.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dW, err := driver.MemAlloc[uint16](len(wHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dW.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dOutTile, err := driver.MemAlloc[uint16](len(wantOut))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dOutTile.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dOutMMA, err := driver.MemAlloc[uint16](len(wantOut))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dOutMMA.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	if err := dX.CopyFromHost(xHost); err != nil {
		return err
	}
	if err := dW.CopyFromHost(wHost); err != nil {
		return err
	}

	if err := LaunchTileLinearBF16(kt.TileLinear, stream, dX, dW, dOutTile, m, k, n); err != nil {
		return err
	}
	if err := LaunchMMALinearBF16(kt.MMALinear64, kt.MMALinear128, stream, dX, dW, dOutMMA, m, k, n); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotTile := make([]uint16, len(wantOut))
	gotMMA := make([]uint16, len(wantOut))
	if err := dOutTile.CopyToHost(gotTile); err != nil {
		return err
	}
	if err := dOutMMA.CopyToHost(gotMMA); err != nil {
		return err
	}

	for i := range wantOut {
		if gotTile[i] != wantOut[i] {
			return fmt.Errorf("mk_tile_linear_bf16 idx %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, gotTile[i], DecodeBF16(gotTile[i]), wantOut[i], DecodeBF16(wantOut[i]))
		}
		if gotMMA[i] != wantOut[i] {
			return fmt.Errorf("mk_mma_linear128_bf16 idx %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, gotMMA[i], DecodeBF16(gotMMA[i]), wantOut[i], DecodeBF16(wantOut[i]))
		}
	}
	t.Logf("mk_tile_linear_bf16 and mk_mma_linear128_bf16 bit-exact match verified (%dx%dx%d)", m, k, n)
	return nil
}

func verifyNativeMoEPipeline(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		numTokens  = 4
		numExperts = 8
		topK       = 2
		hiddenSize = 64
	)
	logits := []float32{
		2.0, -3.0, -3.0, 0.5, -3.0, -3.0, -3.0, -3.0,
		-3.0, 1.5, -3.0, 2.5, -3.0, -3.0, -3.0, -3.0,
		-3.0, -3.0, 1.0, -3.0, -3.0, 3.0, -3.0, -3.0,
		1.2, -3.0, -3.0, 2.2, -3.0, -3.0, -3.0, -3.0,
	}
	cfg := RouterConfig{
		Mode:       RouterSigmoidBiasTopK,
		NumExperts: numExperts,
		TopK:       topK,
		Score:      ScoreSigmoid,
		RouteNorm:  true,
		RouteScale: 1.5,
	}
	wantIdx, wantWeights, fault, err := RouteTokensUniversalHost(logits, numTokens, cfg)
	if err != nil || fault != ArchFaultNone {
		return fmt.Errorf("RouteTokensUniversalHost: fault=%v err=%v", fault, err)
	}
	wantOffsets, wantSortedTok, wantSortedSlots, err := SimulateMoEBucketRoutes(wantIdx, numTokens, topK, numExperts)
	if err != nil {
		return err
	}

	dLogits, err := driver.MemAlloc[float32](len(logits))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dLogits.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dTopIdx, err := driver.MemAlloc[int32](numTokens * topK)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dTopIdx.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dTopW, err := driver.MemAlloc[float32](numTokens * topK)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dTopW.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dOffsets, err := driver.MemAlloc[int32](numExperts + 1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dOffsets.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dSortedTok, err := driver.MemAlloc[int32](numTokens * topK)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dSortedTok.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dSortedSlots, err := driver.MemAlloc[int32](numTokens * topK)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dSortedSlots.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dFault, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dFault.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	if err := dFault.MemsetD32(0, 1); err != nil {
		return err
	}
	if err := dLogits.CopyFromHost(logits); err != nil {
		return err
	}

	var nullBias, nullInvRMS driver.DevicePtr
	if err := LaunchMoERouteTokens(
		kt.MoERouteTokens, stream,
		dLogits, nullBias, nullInvRMS,
		dTopIdx, dTopW,
		numTokens, numExperts, topK, 1, // sigmoid
		true, 1.5, dFault,
	); err != nil {
		return err
	}
	if err := LaunchMoEBucketRoutes(
		kt.MoEBucketRoutes, stream,
		dTopIdx, dOffsets, dSortedTok, dSortedSlots,
		numTokens, topK, numExperts,
	); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotIdx := make([]int32, numTokens*topK)
	gotW := make([]float32, numTokens*topK)
	gotOffsets := make([]int32, numExperts+1)
	gotSortedTok := make([]int32, numTokens*topK)
	gotSortedSlots := make([]int32, numTokens*topK)
	if err := dTopIdx.CopyToHost(gotIdx); err != nil {
		return err
	}
	if err := dTopW.CopyToHost(gotW); err != nil {
		return err
	}
	if err := dOffsets.CopyToHost(gotOffsets); err != nil {
		return err
	}
	if err := dSortedTok.CopyToHost(gotSortedTok); err != nil {
		return err
	}
	if err := dSortedSlots.CopyToHost(gotSortedSlots); err != nil {
		return err
	}

	if !reflect.DeepEqual(gotIdx, wantIdx) {
		return fmt.Errorf("mk_moe_route_tokens topIdx=%v, want %v", gotIdx, wantIdx)
	}
	for i := range wantWeights {
		if math.Abs(float64(gotW[i]-wantWeights[i])) > 1e-5 {
			return fmt.Errorf("mk_moe_route_tokens weight[%d]=%v, want %v", i, gotW[i], wantWeights[i])
		}
	}
	if !reflect.DeepEqual(gotOffsets, wantOffsets) {
		return fmt.Errorf("mk_moe_bucket_routes offsets=%v, want %v", gotOffsets, wantOffsets)
	}
	if !reflect.DeepEqual(gotSortedTok, wantSortedTok) || !reflect.DeepEqual(gotSortedSlots, wantSortedSlots) {
		return fmt.Errorf("mk_moe_bucket_routes sortedTok=%v sortedSlots=%v, want %v / %v",
			gotSortedTok, gotSortedSlots, wantSortedTok, wantSortedSlots)
	}

	// Test mk_moe_combine_tokens
	expOutputs := make([]uint16, numTokens*topK*hiddenSize)
	sharedOut := make([]uint16, numTokens*hiddenSize)
	for i := range expOutputs {
		expOutputs[i] = EncodeBF16(float32((i%9)-4) * 0.25)
	}
	for i := range sharedOut {
		sharedOut[i] = EncodeBF16(0.5)
	}
	wantCombined, err := SimulateMoECombineTokens(expOutputs, sharedOut, gotW, gotIdx, numTokens, topK, hiddenSize, numExperts)
	if err != nil {
		return err
	}

	dExpOut, err := driver.MemAlloc[uint16](len(expOutputs))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dExpOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dSharedOut, err := driver.MemAlloc[uint16](len(sharedOut))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dSharedOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dCombined, err := driver.MemAlloc[uint16](len(wantCombined))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dCombined.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	if err := dExpOut.CopyFromHost(expOutputs); err != nil {
		return err
	}
	if err := dSharedOut.CopyFromHost(sharedOut); err != nil {
		return err
	}
	if err := LaunchMoECombineTokens(
		kt.MoECombineTokens, stream,
		dExpOut, dSharedOut, dTopW, dTopIdx, dCombined,
		numTokens, topK, hiddenSize, numExperts, dFault,
	); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	gotCombined := make([]uint16, len(wantCombined))
	if err := dCombined.CopyToHost(gotCombined); err != nil {
		return err
	}
	for i := range wantCombined {
		if gotCombined[i] != wantCombined[i] {
			return fmt.Errorf("mk_moe_combine_tokens idx %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, gotCombined[i], DecodeBF16(gotCombined[i]), wantCombined[i], DecodeBF16(wantCombined[i]))
		}
	}
	t.Logf("mk_moe_route_tokens, mk_moe_bucket_routes, and mk_moe_combine_tokens bit-exact match verified")
	return nil
}

func verifyNativeAttentionPrefillTC(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		numTokens     = 8
		numQHeads     = 4
		numKVHeads    = 2
		headDim       = 128
		slidingWindow = 4
	)
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	qHost := make([]uint16, numTokens*qDim)
	kHost := make([]uint16, numTokens*kvDim)
	vHost := make([]uint16, numTokens*kvDim)
	gHost := make([]uint16, numTokens*qDim)
	for i := range qHost {
		qHost[i] = EncodeBF16(float32((i%5)-2) * 0.125)
		gHost[i] = EncodeBF16(0.0)
	}
	for i := range kHost {
		kHost[i] = EncodeBF16(float32((i%7)-3) * 0.125)
		vHost[i] = EncodeBF16(float32((i%3)+1) * 0.5)
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	wantOut, err := SimulateAttentionPrefillBF16(qHost, kHost, vHost, gHost, numTokens, numQHeads, numKVHeads, headDim, slidingWindow, scale)
	if err != nil {
		return err
	}

	dQ, err := driver.MemAlloc[uint16](len(qHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dQ.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dK, err := driver.MemAlloc[uint16](len(kHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dK.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dV, err := driver.MemAlloc[uint16](len(vHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dV.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dG, err := driver.MemAlloc[uint16](len(gHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dG.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dOut, err := driver.MemAlloc[uint16](len(wantOut))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	if err := dQ.CopyFromHost(qHost); err != nil {
		return err
	}
	if err := dK.CopyFromHost(kHost); err != nil {
		return err
	}
	if err := dV.CopyFromHost(vHost); err != nil {
		return err
	}
	if err := dG.CopyFromHost(gHost); err != nil {
		return err
	}

	if err := LaunchAttentionPrefillTCBF16(
		kt.AttentionPrefillTC, stream,
		dQ, dK, dV, dG, dOut,
		numTokens, numQHeads, numKVHeads, headDim, slidingWindow, scale,
	); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotOut := make([]uint16, len(wantOut))
	if err := dOut.CopyToHost(gotOut); err != nil {
		return err
	}
	for i := range wantOut {
		diff := math.Abs(float64(DecodeBF16(gotOut[i]) - DecodeBF16(wantOut[i])))
		if diff > 1e-2 {
			return fmt.Errorf("mk_attention_prefill_tc_bf16 idx %d: got %g != want %g",
				i, DecodeBF16(gotOut[i]), DecodeBF16(wantOut[i]))
		}
	}
	t.Logf("mk_attention_prefill_tc_bf16 verified (%d tokens, %d heads, head_dim=%d)", numTokens, numQHeads, headDim)
	return nil
}

func verifyNativeFusedDecodeAndGraphReplay(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		vocabSize  = 256
		hiddenSize = 64
		numBlocks  = 4
	)

	stepState, err := NewDeviceStepState(1)
	if err != nil {
		return err
	}
	if err := stepState.InitDeviceBuffers(driverDeviceBackend{}); err != nil {
		return err
	}
	graphCtrl, err := NewGraphCaptureController(stepState, uintptr(stream), true)
	if err != nil {
		relErr := stepState.Release()
		return errors.Join(err, relErr)
	}
	defer func() {
		if relErr := graphCtrl.Release(); relErr != nil {
			retErr = errors.Join(retErr, relErr)
		}
	}()

	embedHost := make([]uint16, vocabSize*hiddenSize)
	normWHost := make([]uint16, hiddenSize)
	logitsHost := make([]uint16, vocabSize)
	for i := range normWHost {
		normWHost[i] = EncodeBF16(1.0)
	}
	for tok := 0; tok < vocabSize; tok++ {
		for d := 0; d < hiddenSize; d++ {
			embedHost[tok*hiddenSize+d] = EncodeBF16(float32((tok+d)%7+1) * 0.25)
		}
		logitsHost[tok] = EncodeBF16(-5.0)
	}
	const wantWinner = 137
	logitsHost[wantWinner] = EncodeBF16(42.0)

	dEmbed, err := driver.MemAlloc[uint16](len(embedHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dEmbed.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dNormW, err := driver.MemAlloc[uint16](len(normWHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dNormW.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dHidden, err := driver.MemAlloc[uint16](hiddenSize)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dHidden.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dNormOut, err := driver.MemAlloc[uint16](hiddenSize)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dNormOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dLogits, err := driver.MemAlloc[uint16](vocabSize)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dLogits.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dBlockVals, err := driver.MemAlloc[float32](numBlocks)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dBlockVals.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dBlockIdxs, err := driver.MemAlloc[int32](numBlocks)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dBlockIdxs.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	if err := dEmbed.CopyFromHost(embedHost); err != nil {
		return err
	}
	if err := dNormW.CopyFromHost(normWHost); err != nil {
		return err
	}
	if err := dLogits.CopyFromHost(logitsHost); err != nil {
		return err
	}

	dTokenIn := driver.DevicePtr(stepState.DTokenIn)
	dTokenOut := driver.DevicePtr(stepState.DTokenOut)

	err = graphCtrl.ExecuteStep(
		0,
		[]int32{5},
		[]string{"mk_embed_norm_at_bf16", "mk_argmax_stage1_bf16", "mk_argmax_stage2_f32"},
		func(captureStream uintptr) error {
			cs := driver.Stream(captureStream)
			if err := LaunchEmbedNormAtBF16(kt.EmbedNormAt, cs, dEmbed, dTokenIn, dNormW, dHidden, dNormOut, hiddenSize, 1e-5); err != nil {
				return err
			}
			return LaunchArgmaxBlocksBF16(kt.ArgmaxStage1, kt.ArgmaxStage2, cs, dLogits, dBlockVals, dBlockIdxs, dTokenOut, vocabSize, numBlocks)
		},
		nil,
	)
	if err != nil {
		return err
	}

	gotWinner := make([]int32, 1)
	if err := stepState.Backend.CopyToHostInt32(stepState.DTokenOut, gotWinner, 0, false); err != nil {
		return err
	}
	if gotWinner[0] != wantWinner {
		return fmt.Errorf("mk_argmax_blocks_bf16 step 1 winner=%d, want %d", gotWinner[0], wantWinner)
	}

	// Update winner for step 2 and replay captured graph without recapture.
	const wantWinner2 = 211
	logitsHost[wantWinner2] = EncodeBF16(99.0)
	if err := dLogits.CopyFromHostAsync(logitsHost, stream); err != nil {
		return err
	}
	if err := graphCtrl.ReplayStepGraph(1, []int32{wantWinner}, nil); err != nil {
		return err
	}
	if err := stepState.Backend.CopyToHostInt32(stepState.DTokenOut, gotWinner, 0, false); err != nil {
		return err
	}
	if gotWinner[0] != wantWinner2 {
		return fmt.Errorf("mk_argmax_blocks_bf16 step 2 winner=%d, want %d", gotWinner[0], wantWinner2)
	}
	t.Logf("fused decode kernels + CUgraphExec replay verified (captures=%d replays=%d)",
		graphCtrl.CaptureCount, graphCtrl.ReplayCount)
	return nil
}

func TestNativeBatchedPagedFlashDecodingAndGraphBuckets(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	logNVCCVersion(t)

	dev, owner := cudatest.RequireOwned(context.Background(), t)
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	t.Logf("GPU device: %s (compute capability sm_%d%d)", name, major, minor)

	var modCleaner compiledModuleCleaner
	moeCM, err := cudatest.CompileSource(MoEOpsKernelsCUSource(), major, minor)
	if err != nil {
		t.Fatalf("CompileSource(moe_ops.cu) for sm_%d%d failed: %v", major, minor, ReleaseErrorCloser(err))
	}
	t.Cleanup(func() {
		if closeErr := modCleaner.Close(moeCM); closeErr != nil {
			t.Errorf("close moeCM: %v", closeErr)
		}
	})

	moeImage, err := extractCompiledModuleBytes(moeCM)
	if err != nil {
		t.Fatalf("extractCompiledModuleBytes(moe_ops.cu): %v", err)
	}

	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if stream != nil {
		owner.DeferStream(stream)
	}
	if err != nil {
		t.Fatalf("NewStreamWithFlags: %v", err)
	}
	rawStream := stream.Raw()

	err = dev.WithContext(func() (retErr error) {
		modMoE, loadErr := driver.ModuleLoadData(moeImage)
		if loadErr != nil {
			return fmt.Errorf("ModuleLoadData(moe_ops.cu): %w", loadErr)
		}
		defer func() {
			if closeErr := modMoE.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close moe_ops module: %w", closeErr))
			}
		}()

		kt, err := ResolveMoEOpsKernelTable(modMoE)
		if err != nil {
			return err
		}

		return verifyNativeBatchedPagedFlashDecodingAndGraphBuckets(t, kt, rawStream)
	})
	if err != nil {
		t.Fatalf("TestNativeBatchedPagedFlashDecodingAndGraphBuckets: %v", err)
	}
}

func verifyNativeBatchedPagedFlashDecodingAndGraphBuckets(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		numQHeads     = 8
		numKVHeads    = 2
		headDim       = 128
		blockSize     = 16
		maxSeqLen     = 128
		totalBlocks   = 288
		slidingWindow = 0
	)
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	pool, err := NewBatchedPagedKVPool(numKVHeads, headDim, blockSize, totalBlocks, maxSeqLen)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			retErr = errors.Join(retErr, closeErr)
		}
	}()

	bg, err := NewBatchedPagedDecodeGraphBuckets(kt, pool, stream, numQHeads, slidingWindow, scale)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := bg.Close(); closeErr != nil {
			retErr = errors.Join(retErr, closeErr)
		}
	}()

	// 1. Capture CUDA Graphs for all 6 buckets B in {1, 2, 4, 8, 16, 32}.
	if err := bg.CaptureAllBuckets(); err != nil {
		return fmt.Errorf("CaptureAllBuckets: %w", err)
	}
	t.Logf("captured paged FlashDecoding CUDA Graphs for buckets B=%v", PagedDecodeBucketSizes)

	// 2. Verify GPU bit-exact / 1-ULP parity of paged FlashDecoding vs contiguous
	// attention for B=4 sequences of mixed lengths {19, 37, 64, 91} spanning 2..6 blocks.
	seqIDs := []int64{1001, 1002, 1003, 1004}
	targetLens := []int{19, 37, 64, 91}
	batchB := len(seqIDs)

	contigK := make([][]uint16, batchB)
	contigV := make([][]uint16, batchB)
	maxTarget := 0
	for b, L := range targetLens {
		contigK[b] = make([]uint16, maxSeqLen*kvDim)
		contigV[b] = make([]uint16, maxSeqLen*kvDim)
		if L > maxTarget {
			maxTarget = L
		}
	}

	// Interleave prefix appends up to targetLens[b]-1 on host so physical blocks
	// in cudakv.PagedCache are interleaved across the 4 sequences.
	for step := 0; step < maxTarget-1; step++ {
		for b, seqID := range seqIDs {
			if step >= targetLens[b]-1 {
				continue
			}
			kTok := contigK[b][step*kvDim : (step+1)*kvDim]
			vTok := contigV[b][step*kvDim : (step+1)*kvDim]
			for d := 0; d < kvDim; d++ {
				kTok[d] = EncodeBF16(float32(((b*17+step*13+d)%19)-9) * 0.0625)
				vTok[d] = EncodeBF16(float32(((b*23+step*7+d)%15)-7) * 0.0625)
			}
			if err := pool.AppendTokenHost(seqID, kTok, vTok); err != nil {
				return fmt.Errorf("AppendTokenHost(seq=%d, step=%d): %w", seqID, step, err)
			}
		}
	}

	if err := bg.SyncPoolsFromHost(); err != nil {
		return fmt.Errorf("SyncPoolsFromHost: %w", err)
	}

	// Advance cudakv.PagedCache by 1 token for each sequence and append the final token
	// on the GPU via the captured B=4 graph replay.
	kNewHost := make([]uint16, batchB*kvDim)
	vNewHost := make([]uint16, batchB*kvDim)
	qHost := make([]uint16, batchB*qDim)
	gateHost := make([]uint16, batchB*qDim)
	for b := range seqIDs {
		lastPos := targetLens[b] - 1
		kTok := contigK[b][lastPos*kvDim : (lastPos+1)*kvDim]
		vTok := contigV[b][lastPos*kvDim : (lastPos+1)*kvDim]
		for d := 0; d < kvDim; d++ {
			kTok[d] = EncodeBF16(float32(((b*17+lastPos*13+d)%19)-9) * 0.0625)
			vTok[d] = EncodeBF16(float32(((b*23+lastPos*7+d)%15)-7) * 0.0625)
		}
		copy(kNewHost[b*kvDim:(b+1)*kvDim], kTok)
		copy(vNewHost[b*kvDim:(b+1)*kvDim], vTok)
		for d := 0; d < qDim; d++ {
			qHost[b*qDim+d] = EncodeBF16(float32(((b*31+d*5)%17)-8) * 0.0625)
			gateHost[b*qDim+d] = EncodeBF16(float32(((b*11+d*3)%13)-6) * 0.125)
		}
	}

	if err := pool.AdvanceBatchStep(seqIDs); err != nil {
		return fmt.Errorf("AdvanceBatchStep: %w", err)
	}
	blockTable, seqLens, err := pool.BuildBlockTableAndSeqLens(seqIDs, batchB)
	if err != nil {
		return fmt.Errorf("BuildBlockTableAndSeqLens: %w", err)
	}

	if err := bg.ReplayBucket(batchB, blockTable, seqLens, qHost, kNewHost, vNewHost, gateHost); err != nil {
		return fmt.Errorf("ReplayBucket(B=%d): %w", batchB, err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotPagedOut := make([]uint16, batchB*qDim)
	if err := bg.DOut.CopyToHost(gotPagedOut); err != nil {
		return err
	}

	// Run contiguous GPU attention (mk_attention_scores_at_bf16 + mk_attention_output_at_bf16)
	// for each sequence b and verify bit-exact / <= 1 ULP parity against paged GPU output.
	dContigQ, err := driver.MemAlloc[uint16](qDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigQ.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dContigG, err := driver.MemAlloc[uint16](qDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigG.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dContigK, err := driver.MemAlloc[uint16](maxSeqLen * kvDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigK.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dContigV, err := driver.MemAlloc[uint16](maxSeqLen * kvDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigV.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dContigScores, err := driver.MemAlloc[float32](numQHeads * maxSeqLen)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigScores.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dContigOut, err := driver.MemAlloc[uint16](qDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dContigOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	dPos, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dPos.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	maxULP := uint16(0)
	wantAllContig := make([]uint16, batchB*qDim)
	for b := 0; b < batchB; b++ {
		if err := dContigQ.CopyFromHost(qHost[b*qDim : (b+1)*qDim]); err != nil {
			return err
		}
		if err := dContigG.CopyFromHost(gateHost[b*qDim : (b+1)*qDim]); err != nil {
			return err
		}
		if err := dContigK.CopyFromHost(contigK[b]); err != nil {
			return err
		}
		if err := dContigV.CopyFromHost(contigV[b]); err != nil {
			return err
		}
		posSlice := []int32{int32(targetLens[b] - 1)}
		if err := dPos.CopyFromHost(posSlice); err != nil {
			return err
		}
		if err := LaunchAttentionScoresAtBF16(
			kt.AttentionScoresAt, stream,
			dContigQ, dContigK, dContigScores, dPos,
			maxSeqLen, numQHeads, numKVHeads, headDim, slidingWindow, scale,
		); err != nil {
			return err
		}
		if err := LaunchAttentionOutputAtBF16(
			kt.AttentionOutputAt, stream,
			dContigScores, dContigV, dContigG, dContigOut, dPos,
			maxSeqLen, numQHeads, numKVHeads, headDim, slidingWindow,
		); err != nil {
			return err
		}
		if err := stream.Synchronize(); err != nil {
			return err
		}
		gotContig := wantAllContig[b*qDim : (b+1)*qDim]
		if err := dContigOut.CopyToHost(gotContig); err != nil {
			return err
		}

		gotSeq := gotPagedOut[b*qDim : (b+1)*qDim]
		for d := 0; d < qDim; d++ {
			var ulp uint16
			if gotSeq[d] >= gotContig[d] {
				ulp = gotSeq[d] - gotContig[d]
			} else {
				ulp = gotContig[d] - gotSeq[d]
			}
			if ulp > maxULP {
				maxULP = ulp
			}
			if ulp > 1 {
				return fmt.Errorf("paged vs contiguous GPU mismatch at seq %d (len=%d) elem %d: paged=0x%04x (%g) contig=0x%04x (%g) ulp=%d",
					b, targetLens[b], d, gotSeq[d], DecodeBF16(gotSeq[d]), gotContig[d], DecodeBF16(gotContig[d]), ulp)
			}
		}
	}
	t.Logf("GPU paged vs contiguous FlashDecoding parity verified across B=%d mixed lengths %v (max_ulp=%d, block_size=%d)",
		batchB, targetLens, maxULP, blockSize)

	// 2b. Split-KV vs Unsplit GPU & Host Parity across num_splits in {1, 2, 8}:
	if err := SimulatePagedKVAppendBF16(
		pool.KPool, pool.VPool, kNewHost, vNewHost,
		blockTable, seqLens,
		batchB, blockSize, pool.MaxBlocksPerSeq, numKVHeads, headDim,
	); err != nil {
		return fmt.Errorf("SimulatePagedKVAppendBF16: %w", err)
	}
	if err := bg.LaunchEagerUnsplitBucketDeviceOnly(batchB, pool.MaxBlocksPerSeq); err != nil {
		return fmt.Errorf("LaunchEagerUnsplitBucketDeviceOnly: %w", err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	unsplitGPUOut := make([]uint16, batchB*qDim)
	if err := bg.DOut.CopyToHost(unsplitGPUOut); err != nil {
		return err
	}
	for _, numSplits := range []int{1, 2, 8} {
		if err := bg.LaunchEagerBucketWithSplitsDeviceOnly(batchB, pool.MaxBlocksPerSeq, numSplits); err != nil {
			return fmt.Errorf("LaunchEagerBucketWithSplitsDeviceOnly(splits=%d): %w", numSplits, err)
		}
		if err := stream.Synchronize(); err != nil {
			return err
		}
		splitGPUOut := make([]uint16, batchB*qDim)
		if err := bg.DOut.CopyToHost(splitGPUOut); err != nil {
			return err
		}
		wantSplitHost, err := SimulatePagedFlashDecodeSplitKVBF16(
			qHost, pool.KPool, pool.VPool, gateHost,
			blockTable, seqLens,
			batchB, maxSeqLen, blockSize, pool.MaxBlocksPerSeq,
			numQHeads, numKVHeads, headDim, slidingWindow, numSplits, scale,
		)
		if err != nil {
			return fmt.Errorf("SimulatePagedFlashDecodeSplitKVBF16(splits=%d): %w", numSplits, err)
		}
		var maxULPVsUnsplit, maxULPVsHost uint16
		for i := range splitGPUOut {
			var u1, u2 uint16
			if splitGPUOut[i] >= unsplitGPUOut[i] {
				u1 = splitGPUOut[i] - unsplitGPUOut[i]
			} else {
				u1 = unsplitGPUOut[i] - splitGPUOut[i]
			}
			if u1 > maxULPVsUnsplit {
				maxULPVsUnsplit = u1
			}
			if splitGPUOut[i] >= wantSplitHost[i] {
				u2 = splitGPUOut[i] - wantSplitHost[i]
			} else {
				u2 = wantSplitHost[i] - splitGPUOut[i]
			}
			if u2 > maxULPVsHost {
				maxULPVsHost = u2
			}
		}
		if maxULPVsUnsplit > 1 || maxULPVsHost > 1 {
			return fmt.Errorf("split-KV (num_splits=%d) parity failed: max_ulp_vs_unsplit=%d max_ulp_vs_host=%d (want <= 1)",
				numSplits, maxULPVsUnsplit, maxULPVsHost)
		}
		t.Logf("GPU split-KV vs unsplit parity verified (num_splits=%d, B=%d, max_ulp_vs_unsplit=%d, max_ulp_vs_host=%d)",
			numSplits, batchB, maxULPVsUnsplit, maxULPVsHost)
	}

	// 3. GPU Must-Fail Mutation Control: launching with a wrong block_table_stride
	// (MaxBlocksPerSeq + 1) must diverge from the contiguous reference and fail parity.
	wrongStride := pool.MaxBlocksPerSeq + 1
	if err := bg.LaunchEagerBucketDeviceOnly(batchB, wrongStride); err != nil {
		return fmt.Errorf("LaunchEagerBucketDeviceOnly(wrongStride): %w", err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	mutatedGPUOut := make([]uint16, batchB*qDim)
	if err := bg.DOut.CopyToHost(mutatedGPUOut); err != nil {
		return err
	}
	mutationMismatches := 0
	for i := range wantAllContig {
		if mutatedGPUOut[i] != wantAllContig[i] {
			mutationMismatches++
		}
	}
	if mutationMismatches == 0 {
		return fmt.Errorf("GPU mutation gate failed: wrong block_table_stride=%d produced 0 mismatches against contiguous reference",
			wrongStride)
	}
	t.Logf("GPU mutation gate verified: wrong block_table_stride=%d (expected %d) caused %d/%d output mismatches",
		wrongStride, pool.MaxBlocksPerSeq, mutationMismatches, len(wantAllContig))

	// 4. Populate all 32 sequences with mixed lengths in cudakv.PagedCache and measure
	// the tokens/s-vs-B curve over captured graph buckets B in {1, 2, 4, 8, 16, 32}
	// using counterbalanced ABBA ordering.
	for _, seqID := range seqIDs {
		pool.FreeSequence(seqID)
	}
	const maxBenchBatch = 32
	benchSeqIDs := make([]int64, maxBenchBatch)
	mixedBenchLens := []int{35, 52, 68, 87, 103, 121}
	for i := 0; i < maxBenchBatch; i++ {
		sid := int64(2000 + i)
		benchSeqIDs[i] = sid
		seqLen := mixedBenchLens[i%len(mixedBenchLens)]
		if err := pool.AllocSequence(sid, seqLen); err != nil {
			return fmt.Errorf("AllocSequence(sid=%d, len=%d): %w", sid, seqLen, err)
		}
	}

	fullQ := make([]uint16, maxBenchBatch*qDim)
	fullKNew := make([]uint16, maxBenchBatch*kvDim)
	fullVNew := make([]uint16, maxBenchBatch*kvDim)
	fullGate := make([]uint16, maxBenchBatch*qDim)
	for i := range fullQ {
		fullQ[i] = EncodeBF16(float32(((i*7)%19)-9) * 0.0625)
		fullGate[i] = EncodeBF16(float32(((i*3)%13)-6) * 0.125)
	}
	for i := range fullKNew {
		fullKNew[i] = EncodeBF16(float32(((i*11)%17)-8) * 0.0625)
		fullVNew[i] = EncodeBF16(float32(((i*5)%15)-7) * 0.0625)
	}

	// Stage the full 32-sequence block_table and seq_lens on device.
	fullBT, fullSL, err := pool.BuildBlockTableAndSeqLens(benchSeqIDs, maxBenchBatch)
	if err != nil {
		return fmt.Errorf("BuildBlockTableAndSeqLens(32): %w", err)
	}
	if err := bg.StageBucketInputs(maxBenchBatch, fullBT, fullSL, fullQ, fullKNew, fullVNew, fullGate); err != nil {
		return fmt.Errorf("StageBucketInputs(32): %w", err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	// Warmup all 6 buckets before ABBA timing sweeps.
	for _, b := range PagedDecodeBucketSizes {
		for w := 0; w < 10; w++ {
			if err := bg.ReplayBucketDeviceOnly(b); err != nil {
				return err
			}
		}
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	// ABBA sweep ordering across B in {1, 2, 4, 8, 16, 32}:
	// Pass A: ascending  [1, 2, 4, 8, 16, 32]
	// Pass B: descending [32, 16, 8, 4, 2, 1]
	// Pass B: descending [32, 16, 8, 4, 2, 1]
	// Pass A: ascending  [1, 2, 4, 8, 16, 32]
	// Plus per-bucket ABBA comparison of Graph Replay (A) vs Eager Launch (B).
	const (
		abbaRounds    = 3
		itersPerTrial = 50
	)
	graphSamplesUS := make(map[int][]float64, len(PagedDecodeBucketSizes))
	eagerSamplesUS := make(map[int][]float64, len(PagedDecodeBucketSizes))

	measureGraphTrial := func(bucketB int) (float64, error) {
		if err := stream.Synchronize(); err != nil {
			return 0, err
		}
		start := time.Now()
		for i := 0; i < itersPerTrial; i++ {
			if err := bg.ReplayBucketDeviceOnly(bucketB); err != nil {
				return 0, err
			}
		}
		if err := stream.Synchronize(); err != nil {
			return 0, err
		}
		return float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(itersPerTrial), nil
	}

	measureEagerTrial := func(bucketB int) (float64, error) {
		if err := stream.Synchronize(); err != nil {
			return 0, err
		}
		start := time.Now()
		for i := 0; i < itersPerTrial; i++ {
			if err := bg.LaunchEagerBucketDeviceOnly(bucketB, pool.MaxBlocksPerSeq); err != nil {
				return 0, err
			}
		}
		if err := stream.Synchronize(); err != nil {
			return 0, err
		}
		return float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(itersPerTrial), nil
	}

	descBuckets := make([]int, len(PagedDecodeBucketSizes))
	for i, b := range PagedDecodeBucketSizes {
		descBuckets[len(PagedDecodeBucketSizes)-1-i] = b
	}
	abbaBucketOrder := [][]int{
		PagedDecodeBucketSizes, // A (ascending)
		descBuckets,            // B (descending)
		descBuckets,            // B (descending)
		PagedDecodeBucketSizes, // A (ascending)
	}

	for r := 0; r < abbaRounds; r++ {
		for _, passBuckets := range abbaBucketOrder {
			for _, b := range passBuckets {
				// Within each bucket visit, run ABBA interleaved Graph (A) vs Eager (B).
				g1, err := measureGraphTrial(b)
				if err != nil {
					return err
				}
				e1, err := measureEagerTrial(b)
				if err != nil {
					return err
				}
				e2, err := measureEagerTrial(b)
				if err != nil {
					return err
				}
				g2, err := measureGraphTrial(b)
				if err != nil {
					return err
				}
				graphSamplesUS[b] = append(graphSamplesUS[b], g1, g2)
				eagerSamplesUS[b] = append(eagerSamplesUS[b], e1, e2)
			}
		}
	}

	medianAndSpread := func(xs []float64) (med, minV, maxV float64) {
		cp := append([]float64(nil), xs...)
		sort.Float64s(cp)
		n := len(cp)
		if n == 0 {
			return 0, 0, 0
		}
		if n%2 == 1 {
			med = cp[n/2]
		} else {
			med = 0.5 * (cp[n/2-1] + cp[n/2])
		}
		return med, cp[0], cp[n-1]
	}

	t.Logf("GB10 1-Layer Paged FlashDecoding attn_step_seq/s-vs-B Curve (max_seq_len=128, ABBA counterbalanced, %d trials x %d replays/bucket):",
		len(graphSamplesUS[1]), itersPerTrial)
	t.Logf("%-6s | %-14s | %-19s | %-20s | %-14s | %-20s | %-10s",
		"B", "Graph Med (us)", "Graph Min-Max (us)", "Graph attn_step_seq/s", "Eager Med (us)", "Eager attn_step_seq/s", "Scale vs B1")

	var baseAttnStepSeqPerSec float64
	for _, b := range PagedDecodeBucketSizes {
		gMed, gMin, gMax := medianAndSpread(graphSamplesUS[b])
		eMed, _, _ := medianAndSpread(eagerSamplesUS[b])
		gAttnStepSeqPerSec := float64(b) * 1e6 / gMed
		eAttnStepSeqPerSec := float64(b) * 1e6 / eMed
		if b == 1 {
			baseAttnStepSeqPerSec = gAttnStepSeqPerSec
		}
		scaleVsB1 := gAttnStepSeqPerSec / baseAttnStepSeqPerSec
		t.Logf("%-6d | %14.2f | %8.2f - %-8.2f | %20.1f | %14.2f | %20.1f | %9.2fx",
			b, gMed, gMin, gMax, gAttnStepSeqPerSec, eMed, eAttnStepSeqPerSec, scaleVsB1)
	}

	// 5. Long-context (max_seq_len = 4096 and 32768) 1-layer paged attention benchmark
	// at B=1 and B=32 under ABBA ordering, measuring attn_step_seq/s and effective KV BW.
	return verifyNativeBatchedPagedLongContext(t, kt, stream)
}

func verifyNativeBatchedPagedLongContext(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		numQHeads     = 8
		numKVHeads    = 2
		headDim       = 128
		blockSize     = 16
		slidingWindow = 0
	)
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	medianAndSpread := func(xs []float64) (med, minV, maxV float64) {
		cp := append([]float64(nil), xs...)
		sort.Float64s(cp)
		n := len(cp)
		if n == 0 {
			return 0, 0, 0
		}
		if n%2 == 1 {
			med = cp[n/2]
		} else {
			med = 0.5 * (cp[n/2-1] + cp[n/2])
		}
		return med, cp[0], cp[n-1]
	}

	longContexts := []struct {
		maxSeqLen   int
		itersPerRun int
	}{
		{maxSeqLen: 4096, itersPerRun: 20},
		{maxSeqLen: 32768, itersPerRun: 10},
	}

	gb10Ceiling, err := diag.LookupDeviceCeiling("NVIDIA GB10", diag.DeviceResident)
	if err != nil {
		return fmt.Errorf("LookupDeviceCeiling(NVIDIA GB10): %w", err)
	}
	rooflineModel := diag.NewModelWithCeiling(gb10Ceiling)

	// The DRAM bar applies only where the KV working set cannot stay in L2.
	// A smaller one is read from L2 on every replay after the first, so its
	// time is a latency, logged but not judged against DRAM bandwidth.
	ctxDev, err := driver.CtxGetDevice()
	if err != nil {
		return fmt.Errorf("current device: %w", err)
	}
	l2Bytes, err := ctxDev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		return fmt.Errorf("L2 cache size: %w", err)
	}
	if l2Bytes <= 0 {
		return fmt.Errorf("L2 cache size %d bytes", l2Bytes)
	}
	t.Logf("device L2 cache: %d bytes (%.1f MiB)", l2Bytes, float64(l2Bytes)/(1<<20))

	// Measure GB10 cold-ring LPDDR5X bandwidth on a 128 MiB transfer rotated across
	// a >=512 MiB working set using cudaroofline.ColdRingPlan + CheckColdBenchmark.
	const sustainedCopyBytes = int64(128 * 1024 * 1024)
	ringSlots, ringTotalBytes, err := diag.ColdRingPlan(sustainedCopyBytes, diag.DefaultMinWorkingSetBytes)
	if err != nil {
		return fmt.Errorf("ColdRingPlan: %w", err)
	}
	sustainedElems := int(sustainedCopyBytes / 4) // each src/dst buffer is 64 MiB (uint16)
	dCopySrcRing := make([]driver.DevicePtr, ringSlots)
	dCopyDstRing := make([]driver.DevicePtr, ringSlots)
	for s := 0; s < ringSlots; s++ {
		srcBuf, allocErr := driver.MemAlloc[uint16](sustainedElems)
		if allocErr != nil {
			return fmt.Errorf("alloc dCopySrcRing[%d]: %w", s, allocErr)
		}
		dCopySrcRing[s] = srcBuf
		defer func(buf driver.DevicePtr) {
			if freeErr := buf.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}(srcBuf)
		dstBuf, allocErr := driver.MemAlloc[uint16](sustainedElems)
		if allocErr != nil {
			return fmt.Errorf("alloc dCopyDstRing[%d]: %w", s, allocErr)
		}
		dCopyDstRing[s] = dstBuf
		defer func(buf driver.DevicePtr) {
			if freeErr := buf.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}(dstBuf)
	}
	for w := 0; w < ringSlots; w++ {
		if err := LaunchKVCopyBWBF16(kt.KVCopyBW, stream, dCopySrcRing[w], dCopyDstRing[w], sustainedCopyBytes); err != nil {
			return err
		}
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	sustainedSamplesUS := make([]float64, 0, 8)
	for tIdx := 0; tIdx < 8; tIdx++ {
		const copyIters = 10
		if err := stream.Synchronize(); err != nil {
			return err
		}
		start := time.Now()
		for i := 0; i < copyIters; i++ {
			slot := (tIdx*copyIters + i) % ringSlots
			if err := LaunchKVCopyBWBF16(kt.KVCopyBW, stream, dCopySrcRing[slot], dCopyDstRing[slot], sustainedCopyBytes); err != nil {
				return err
			}
		}
		if err := stream.Synchronize(); err != nil {
			return err
		}
		us := float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(copyIters)
		sustainedSamplesUS = append(sustainedSamplesUS, us)
	}
	sustMedUS, sustMinUS, sustMaxUS := medianAndSpread(sustainedSamplesUS)
	coldCopyCheck, err := rooflineModel.CheckColdBenchmark(diag.ColdCheckInput{
		Name:              "mk_kv_copy_bw_bf16",
		BytesPerIter:      sustainedCopyBytes,
		DistinctBuffers:   ringSlots,
		WorkingSetBytes:   ringTotalBytes,
		DurationPerIterNs: sustMedUS * 1e3,
	})
	if err != nil {
		return fmt.Errorf("CheckColdBenchmark(mk_kv_copy_bw_bf16): %w", err)
	}
	sustCopyGBps := coldCopyCheck.AchievedGBps
	t.Logf("GB10 Cold-Ring Self-Check (%s, N=%d trials x 10 iters): med=%.2f us (%.2f - %.2f us) | %s",
		coldCopyCheck.Name, len(sustainedSamplesUS), sustMedUS, sustMinUS, sustMaxUS, coldCopyCheck.Format)

	t.Logf("GB10 Long-Context 1-Layer Split-KV Paged FlashDecoding Benchmark vs cudaroofline %.1f GB/s (%s) ceiling (B=1 vs B=32, ABBA counterbalanced):",
		gb10Ceiling.PeakMemoryGBps, gb10Ceiling.MemoryProvenance)
	t.Logf("%-8s | %-4s | %-6s | %-13s | %-18s | %-16s | %-12s | %-12s | %-12s | %-12s | %-10s",
		"max_seq", "B", "splits", "Graph Med(us)", "Graph Min-Max(us)", "attn_step_seq/s", "Eager Med(us)", "Copy Med(us)", "Eff BW GB/s", "% Ceiling", "% Copy BW")

	for _, lc := range longContexts {
		const maxBenchBatch = 32
		blocksPerSeq := lc.maxSeqLen / blockSize
		totalBlocks := maxBenchBatch * blocksPerSeq

		pool, err := NewBatchedPagedKVPool(numKVHeads, headDim, blockSize, totalBlocks, lc.maxSeqLen)
		if err != nil {
			return fmt.Errorf("NewBatchedPagedKVPool(maxSeq=%d): %w", lc.maxSeqLen, err)
		}

		var lcErr error
		func() {
			defer func() {
				if closeErr := pool.Close(); closeErr != nil {
					lcErr = errors.Join(lcErr, closeErr)
				}
			}()

			bg, err := NewBatchedPagedDecodeGraphBuckets(kt, pool, stream, numQHeads, slidingWindow, scale)
			if err != nil {
				lcErr = err
				return
			}
			defer func() {
				if closeErr := bg.Close(); closeErr != nil {
					lcErr = errors.Join(lcErr, closeErr)
				}
			}()

			if err := bg.CaptureAllBuckets(); err != nil {
				lcErr = fmt.Errorf("CaptureAllBuckets(maxSeq=%d): %w", lc.maxSeqLen, err)
				return
			}

			benchSeqIDs := make([]int64, maxBenchBatch)
			for i := 0; i < maxBenchBatch; i++ {
				sid := int64(5000 + i)
				benchSeqIDs[i] = sid
				if err := pool.AllocSequence(sid, lc.maxSeqLen); err != nil {
					lcErr = fmt.Errorf("AllocSequence(maxSeq=%d, sid=%d): %w", lc.maxSeqLen, sid, err)
					return
				}
			}

			fullQ := make([]uint16, maxBenchBatch*qDim)
			fullKNew := make([]uint16, maxBenchBatch*kvDim)
			fullVNew := make([]uint16, maxBenchBatch*kvDim)
			fullGate := make([]uint16, maxBenchBatch*qDim)
			for i := range fullQ {
				fullQ[i] = EncodeBF16(float32(((i*7)%19)-9) * 0.0625)
				fullGate[i] = EncodeBF16(float32(((i*3)%13)-6) * 0.125)
			}
			for i := range fullKNew {
				fullKNew[i] = EncodeBF16(float32(((i*11)%17)-8) * 0.0625)
				fullVNew[i] = EncodeBF16(float32(((i*5)%15)-7) * 0.0625)
			}

			fullBT, fullSL, err := pool.BuildBlockTableAndSeqLens(benchSeqIDs, maxBenchBatch)
			if err != nil {
				lcErr = err
				return
			}
			if err := bg.StageBucketInputs(maxBenchBatch, fullBT, fullSL, fullQ, fullKNew, fullVNew, fullGate); err != nil {
				lcErr = err
				return
			}
			if err := stream.Synchronize(); err != nil {
				lcErr = err
				return
			}

			buckets := []int{1, 32}
			for _, b := range buckets {
				for w := 0; w < 5; w++ {
					if err := bg.ReplayBucketDeviceOnly(b); err != nil {
						lcErr = err
						return
					}
				}
			}
			if err := stream.Synchronize(); err != nil {
				lcErr = err
				return
			}

			graphSamples := make(map[int][]float64, 2)
			eagerSamples := make(map[int][]float64, 2)
			copySamples := make(map[int][]float64, 2)

			measureGraph := func(bucketB int) (float64, error) {
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				start := time.Now()
				for i := 0; i < lc.itersPerRun; i++ {
					if err := bg.ReplayBucketDeviceOnly(bucketB); err != nil {
						return 0, err
					}
				}
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				return float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(lc.itersPerRun), nil
			}
			measureEager := func(bucketB int) (float64, error) {
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				start := time.Now()
				for i := 0; i < lc.itersPerRun; i++ {
					if err := bg.LaunchEagerBucketDeviceOnly(bucketB, pool.MaxBlocksPerSeq); err != nil {
						return 0, err
					}
				}
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				return float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(lc.itersPerRun), nil
			}
			measureCopy := func(bucketB int) (float64, error) {
				kvBytes := int64(bucketB) * int64(lc.maxSeqLen) * int64(2*numKVHeads*headDim*2)
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				start := time.Now()
				for i := 0; i < lc.itersPerRun; i++ {
					if err := LaunchKVCopyBWBF16(kt.KVCopyBW, stream, bg.DKPool, bg.DVPool, kvBytes); err != nil {
						return 0, err
					}
				}
				if err := stream.Synchronize(); err != nil {
					return 0, err
				}
				return float64(time.Since(start).Nanoseconds()) / 1000.0 / float64(lc.itersPerRun), nil
			}

			abbaOrders := [][]int{{1, 32}, {32, 1}, {32, 1}, {1, 32}}
			for _, order := range abbaOrders {
				for _, b := range order {
					g1, err := measureGraph(b)
					if err != nil {
						lcErr = err
						return
					}
					e1, err := measureEager(b)
					if err != nil {
						lcErr = err
						return
					}
					c1, err := measureCopy(b)
					if err != nil {
						lcErr = err
						return
					}
					c2, err := measureCopy(b)
					if err != nil {
						lcErr = err
						return
					}
					e2, err := measureEager(b)
					if err != nil {
						lcErr = err
						return
					}
					g2, err := measureGraph(b)
					if err != nil {
						lcErr = err
						return
					}
					graphSamples[b] = append(graphSamples[b], g1, g2)
					eagerSamples[b] = append(eagerSamples[b], e1, e2)
					copySamples[b] = append(copySamples[b], c1, c2)
				}
			}

			for _, b := range buckets {
				gMed, gMin, gMax := medianAndSpread(graphSamples[b])
				eMed, _, _ := medianAndSpread(eagerSamples[b])
				cMed, _, _ := medianAndSpread(copySamples[b])
				gSeqPerSec := float64(b) * 1e6 / gMed
				// Effective KV cache bytes read (K + V in BF16 = 2 * 2 bytes per element)
				// and attention QK^T + PV FLOPs (4 * B * numQHeads * headDim * maxSeqLen).
				kvBytesInt := int64(b) * int64(lc.maxSeqLen) * int64(2*numKVHeads*headDim*2)
				attnFLOPs := uint64(4) * uint64(b) * uint64(numQHeads) * uint64(headDim) * uint64(lc.maxSeqLen)
				kvBytes := float64(kvBytesInt)
				effGBps := kvBytes / (gMed * 1e3)
				sameSizeCopyGBps := kvBytes / (cMed * 1e3)
				pt := rooflineModel.Evaluate(fmt.Sprintf("split_kv_seq%d_b%d", lc.maxSeqLen, b), attnFLOPs, uint64(kvBytesInt), uint64(math.Round(gMed*1e3)))
				pctOfCeiling := 100.0 * pt.Efficiency
				pctOfCopy := 100.0 * effGBps / sustCopyGBps
				numSplits := ChoosePagedFlashDecodeSplits(b, numKVHeads, lc.maxSeqLen, blockSize)
				t.Logf("%-8d | %-4d | %-6d | %13.2f | %7.2f - %-8.2f | %16.1f | %12.2f | %12.2f | %12.2f | %11.1f%% | %9.1f%% (ceiling=%.1f, cold_copy=%.2f, same_size_copy=%.2f GB/s)",
					lc.maxSeqLen, b, numSplits, gMed, gMin, gMax, gSeqPerSec, eMed, cMed, effGBps, pctOfCeiling, pctOfCopy, gb10Ceiling.PeakMemoryGBps, sustCopyGBps, sameSizeCopyGBps)
				if b == 1 && kvBytesInt <= int64(l2Bytes) {
					t.Logf("max_seq=%d B=1: KV working set %d bytes fits the %d-byte L2; %.2f us per step is a latency, not judged against DRAM bandwidth",
						lc.maxSeqLen, kvBytesInt, l2Bytes, gMed)
					continue
				}
				if b == 1 && pctOfCeiling < 60.0 {
					lcErr = fmt.Errorf("max_seq=%d B=1 split-KV bandwidth %.2f GB/s is %.1f%% of cudaroofline ceiling %.1f GB/s (want >= 60%%)",
						lc.maxSeqLen, effGBps, pctOfCeiling, gb10Ceiling.PeakMemoryGBps)
					return
				}
			}
		}()
		if lcErr != nil {
			return lcErr
		}
	}
	return nil
}

func TestNativeBatchedPagedModelDecoder(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	logNVCCVersion(t)

	dev, owner := cudatest.RequireOwned(context.Background(), t)
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	t.Logf("GPU device: %s (compute capability sm_%d%d)", name, major, minor)

	var modCleaner compiledModuleCleaner
	moeCM, err := cudatest.CompileSource(MoEOpsKernelsCUSource(), major, minor)
	if err != nil {
		t.Fatalf("CompileSource(moe_ops.cu) for sm_%d%d failed: %v", major, minor, ReleaseErrorCloser(err))
	}
	t.Cleanup(func() {
		if closeErr := modCleaner.Close(moeCM); closeErr != nil {
			t.Errorf("close moeCM: %v", closeErr)
		}
	})

	moeImage, err := extractCompiledModuleBytes(moeCM)
	if err != nil {
		t.Fatalf("extractCompiledModuleBytes(moe_ops.cu): %v", err)
	}

	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if stream != nil {
		owner.DeferStream(stream)
	}
	if err != nil {
		t.Fatalf("NewStreamWithFlags: %v", err)
	}
	rawStream := stream.Raw()

	err = dev.WithContext(func() (retErr error) {
		modMoE, loadErr := driver.ModuleLoadData(moeImage)
		if loadErr != nil {
			return fmt.Errorf("ModuleLoadData(moe_ops.cu): %w", loadErr)
		}
		defer func() {
			if closeErr := modMoE.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close moe_ops module: %w", closeErr))
			}
		}()

		kt, err := ResolveMoEOpsKernelTable(modMoE)
		if err != nil {
			return err
		}

		return verifyNativeBatchedPagedModelDecoder(t, kt, rawStream)
	})
	if err != nil {
		t.Fatalf("TestNativeBatchedPagedModelDecoder: %v", err)
	}
}

func verifyNativeBatchedPagedModelDecoder(t *testing.T, kt *MoEOpsKernelTable, stream driver.Stream) (retErr error) {
	t.Helper()
	cfg := BatchedPagedModelConfig{
		NumLayers:       2,
		VocabSize:       128,
		HiddenSize:      64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         16,
		NumExperts:      4,
		TopK:            2,
		MoEInterSize:    64,
		BlockSize:       4,
		TotalBlocks:     256,
		MaxSeqLen:       32,
		SlidingWindow:   0,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
		RouteScale:      1.0,
		RouteNorm:       true,
		RouterScoreFunc: 1,
		ActKind:         0,
	}
	w := NewDeterministicBatchedPagedModelWeights(cfg)

	prompts := [][]int32{
		{3, 7, 11, 15, 19, 23},
		{2, 5, 8, 12, 16, 20, 24, 28, 31},
		{1, 4, 9, 13, 17, 21, 25, 29, 33, 37},
		{6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54},
	}
	batchB := len(prompts)
	const decodeSteps = 3

	// 1. Run each sequence individually at B=1 on the GPU using captured B=1 graph replay.
	b1Dec, err := NewBatchedPagedModelDecoder(cfg, w, kt, stream)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := b1Dec.Close(); closeErr != nil {
			retErr = errors.Join(retErr, closeErr)
		}
	}()
	if err := b1Dec.CaptureAllBuckets(); err != nil {
		return fmt.Errorf("b1Dec.CaptureAllBuckets: %w", err)
	}

	wantB1Tokens := make([][]int32, batchB)
	wantB1FinalLogits := make([][]uint16, batchB)
	for b := 0; b < batchB; b++ {
		seqID := int64(300 + b)
		var curTok int32
		for _, tok := range prompts[b] {
			for l := 0; l < cfg.NumLayers; l++ {
				if err := b1Dec.Layers[l].Pool.AdvanceBatchStep([]int64{seqID}); err != nil {
					return err
				}
			}
			bt, sl, err := b1Dec.Layers[0].Pool.BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				return err
			}
			outToks, err := b1Dec.ReplayBucket(1, []int32{tok}, bt, sl)
			if err != nil {
				return err
			}
			curTok = outToks[0]
		}
		wantB1Tokens[b] = append(wantB1Tokens[b], curTok)
		for dStep := 0; dStep < decodeSteps; dStep++ {
			for l := 0; l < cfg.NumLayers; l++ {
				if err := b1Dec.Layers[l].Pool.AdvanceBatchStep([]int64{seqID}); err != nil {
					return err
				}
			}
			bt, sl, err := b1Dec.Layers[0].Pool.BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				return err
			}
			outToks, err := b1Dec.ReplayBucket(1, []int32{curTok}, bt, sl)
			if err != nil {
				return err
			}
			curTok = outToks[0]
			wantB1Tokens[b] = append(wantB1Tokens[b], curTok)
			if dStep == decodeSteps-1 {
				logitsHost := make([]uint16, decMaxLogits(b1Dec, 1))
				if err := b1Dec.DLogits.CopyToHost(logitsHost); err != nil {
					return err
				}
				wantB1FinalLogits[b] = append([]uint16(nil), logitsHost[:cfg.VocabSize]...)
			}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			b1Dec.Layers[l].Pool.FreeSequence(seqID)
		}
	}

	// 2. Interleave prompts in a multi-sequence BatchedPagedModelDecoder and run
	// batched paged decode at B=4 via captured B=4 graph replay.
	batchDec, err := NewBatchedPagedModelDecoder(cfg, w, kt, stream)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := batchDec.Close(); closeErr != nil {
			retErr = errors.Join(retErr, closeErr)
		}
	}()
	if err := batchDec.CaptureAllBuckets(); err != nil {
		return fmt.Errorf("batchDec.CaptureAllBuckets: %w", err)
	}

	seqIDs := []int64{701, 702, 703, 704}
	maxPromptLen := 0
	for _, p := range prompts {
		if len(p) > maxPromptLen {
			maxPromptLen = len(p)
		}
	}
	for step := 0; step < maxPromptLen-1; step++ {
		for b, seqID := range seqIDs {
			if step >= len(prompts[b])-1 {
				continue
			}
			for l := 0; l < cfg.NumLayers; l++ {
				if err := batchDec.Layers[l].Pool.AdvanceBatchStep([]int64{seqID}); err != nil {
					return err
				}
			}
			bt, sl, err := batchDec.Layers[0].Pool.BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				return err
			}
			if _, err := batchDec.ReplayBucket(1, []int32{prompts[b][step]}, bt, sl); err != nil {
				return err
			}
		}
	}

	curBatchToks := make([]int32, batchB)
	for b := 0; b < batchB; b++ {
		curBatchToks[b] = prompts[b][len(prompts[b])-1]
	}
	gotBatchedTokens := make([][]int32, batchB)
	var finalBT, finalSL, penultimateToks []int32

	for dStep := 0; dStep <= decodeSteps; dStep++ {
		for l := 0; l < cfg.NumLayers; l++ {
			if err := batchDec.Layers[l].Pool.AdvanceBatchStep(seqIDs); err != nil {
				return err
			}
		}
		bt, sl, err := batchDec.Layers[0].Pool.BuildBlockTableAndSeqLens(seqIDs, batchB)
		if err != nil {
			return err
		}
		if dStep == decodeSteps {
			finalBT = bt
			finalSL = sl
			penultimateToks = append([]int32(nil), curBatchToks...)
		}
		nextToks, err := batchDec.ReplayBucket(batchB, curBatchToks, bt, sl)
		if err != nil {
			return err
		}
		for b := 0; b < batchB; b++ {
			gotBatchedTokens[b] = append(gotBatchedTokens[b], nextToks[b])
		}
		curBatchToks = nextToks
	}

	gotBatchLogits := make([]uint16, batchDec.MaxBatch*cfg.VocabSize)
	if err := batchDec.DLogits.CopyToHost(gotBatchLogits); err != nil {
		return err
	}
	maxULP := uint16(0)
	for b := 0; b < batchB; b++ {
		if !reflect.DeepEqual(gotBatchedTokens[b], wantB1Tokens[b]) {
			return fmt.Errorf("GPU full-model batched decode seq %d greedy tokens=%v, want B=1 tokens=%v",
				b, gotBatchedTokens[b], wantB1Tokens[b])
		}
		gotRow := gotBatchLogits[b*cfg.VocabSize : (b+1)*cfg.VocabSize]
		wantRow := wantB1FinalLogits[b]
		for v := 0; v < cfg.VocabSize; v++ {
			var ulp uint16
			if gotRow[v] >= wantRow[v] {
				ulp = gotRow[v] - wantRow[v]
			} else {
				ulp = wantRow[v] - gotRow[v]
			}
			if ulp > maxULP {
				maxULP = ulp
			}
			if ulp > 1 {
				return fmt.Errorf("GPU full-model batched decode seq %d vocab %d logit mismatch: got=0x%04x want=0x%04x ulp=%d",
					b, v, gotRow[v], wantRow[v], ulp)
			}
		}
	}
	t.Logf("GPU full-model batched paged decode parity verified across B=%d mixed lengths (greedy tokens identical to B=1: %v, max_logit_ulp=%d)",
		batchB, gotBatchedTokens, maxULP)

	// 3. GPU Must-Fail Mutation Control on full-model decode step: wrong block_table_stride.
	if err := batchDec.StageBucketInputs(batchB, penultimateToks, finalBT, finalSL); err != nil {
		return err
	}
	wrongStride := batchDec.Layers[0].Pool.MaxBlocksPerSeq + 1
	if err := batchDec.LaunchModelStepOnStream(stream, batchB, wrongStride); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	mutatedLogits := make([]uint16, batchDec.MaxBatch*cfg.VocabSize)
	if err := batchDec.DLogits.CopyToHost(mutatedLogits); err != nil {
		return err
	}
	logitMismatches := 0
	for b := 0; b < batchB; b++ {
		gotRow := mutatedLogits[b*cfg.VocabSize : (b+1)*cfg.VocabSize]
		wantRow := wantB1FinalLogits[b]
		for v := 0; v < cfg.VocabSize; v++ {
			if gotRow[v] != wantRow[v] {
				logitMismatches++
			}
		}
	}
	if logitMismatches == 0 {
		return fmt.Errorf("GPU full-model mutation gate failed: wrong block_table_stride=%d produced 0 logit mismatches", wrongStride)
	}
	t.Logf("GPU full-model mutation gate verified: wrong block_table_stride=%d caused %d/%d logit mismatches",
		wrongStride, logitMismatches, batchB*cfg.VocabSize)

	return nil
}

func decMaxLogits(dec *BatchedPagedModelDecoder, minBatch int) int {
	b := dec.MaxBatch
	if minBatch > b {
		b = minBatch
	}
	return b * dec.Cfg.VocabSize
}
