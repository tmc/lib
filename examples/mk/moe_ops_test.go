package main

import (
	"math"
	"strings"
	"testing"
)

func TestMoEOpsKernelsSourceAndHostReferences(t *testing.T) {
	src := MoEOpsKernelsCUSource()
	if len(src) == 0 {
		t.Fatal("MoEOpsKernelsCUSource returned empty source")
	}
	for _, name := range MoEOpsKernelNames() {
		if !strings.Contains(src, name) {
			t.Fatalf("MoEOpsKernelsCUSource missing kernel entrypoint %q", name)
		}
	}

	t.Run("SimulateTileLinearBF16", func(t *testing.T) {
		const (
			m = 4
			k = 8
			n = 6
		)
		x := make([]uint16, m*k)
		w := make([]uint16, n*k)
		for i := range x {
			x[i] = EncodeBF16(float32((i%5)-2) * 0.5)
		}
		for i := range w {
			w[i] = EncodeBF16(float32((i%7)-3) * 0.25)
		}
		out, err := SimulateTileLinearBF16(x, w, m, k, n)
		if err != nil {
			t.Fatalf("SimulateTileLinearBF16: %v", err)
		}
		if len(out) != m*n {
			t.Fatalf("len(out) = %d, want %d", len(out), m*n)
		}
	})

	t.Run("SimulateMoEBucketRoutesAndCombine", func(t *testing.T) {
		const (
			numTokens  = 4
			topK       = 2
			numExperts = 8
			hiddenSize = 8
		)
		topIndices := []int32{
			3, 1,
			0, 3,
			5, 1,
			3, 0,
		}
		offsets, sortedTok, sortedSlots, err := SimulateMoEBucketRoutes(topIndices, numTokens, topK, numExperts)
		if err != nil {
			t.Fatalf("SimulateMoEBucketRoutes: %v", err)
		}
		if offsets[numExperts] != int32(numTokens*topK) {
			t.Fatalf("total routed = %d, want %d", offsets[numExperts], numTokens*topK)
		}
		// Expert 3 was selected 3 times (tokens 0, 1, 3).
		if got := offsets[4] - offsets[3]; got != 3 {
			t.Fatalf("expert 3 count = %d, want 3 (sortedTok=%v sortedSlots=%v)", got, sortedTok, sortedSlots)
		}

		expOut := make([]uint16, numTokens*topK*hiddenSize)
		sharedOut := make([]uint16, numTokens*hiddenSize)
		for i := range expOut {
			expOut[i] = EncodeBF16(float32((i%9)-4) * 0.25)
		}
		for i := range sharedOut {
			sharedOut[i] = EncodeBF16(0.5)
		}
		weights := []float32{
			0.6, 0.4,
			0.7, 0.3,
			0.5, 0.5,
			0.8, 0.2,
		}
		combined, err := SimulateMoECombineTokens(expOut, sharedOut, weights, topIndices, numTokens, topK, hiddenSize, numExperts)
		if err != nil {
			t.Fatalf("SimulateMoECombineTokens: %v", err)
		}
		if len(combined) != numTokens*hiddenSize {
			t.Fatalf("len(combined) = %d, want %d", len(combined), numTokens*hiddenSize)
		}
	})

	t.Run("SimulateAttentionPrefillBF16", func(t *testing.T) {
		const (
			numTokens     = 4
			numQHeads     = 4
			numKVHeads    = 2
			headDim       = 8
			slidingWindow = 2
		)
		qDim := numQHeads * headDim
		kvDim := numKVHeads * headDim
		q := make([]uint16, numTokens*qDim)
		k := make([]uint16, numTokens*kvDim)
		v := make([]uint16, numTokens*kvDim)
		gate := make([]uint16, numTokens*qDim)
		for i := range q {
			q[i] = EncodeBF16(float32((i%5)-2) * 0.25)
			gate[i] = EncodeBF16(0.0) // sigmoid(0) = 0.5
		}
		for i := range k {
			k[i] = EncodeBF16(float32((i%7)-3) * 0.125)
			v[i] = EncodeBF16(1.0)
		}
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		out, err := SimulateAttentionPrefillBF16(q, k, v, gate, numTokens, numQHeads, numKVHeads, headDim, slidingWindow, scale)
		if err != nil {
			t.Fatalf("SimulateAttentionPrefillBF16: %v", err)
		}
		// Since V=1.0 everywhere and gate=0.0 (sigmoid=0.5), every output element must be 0.5!
		for i, b := range out {
			got := DecodeBF16(b)
			if math.Abs(float64(got-0.5)) > 1e-3 {
				t.Fatalf("out[%d] = %v, want 0.5", i, got)
			}
		}
	})
}

func TestBatchedPagedFlashDecodingParityAndMutation(t *testing.T) {
	src := MoEOpsKernelsCUSource()
	for _, wantKernel := range []string{
		"mk_paged_kv_append_bf16",
		"mk_paged_attention_scores_bf16",
		"mk_paged_attention_output_bf16",
	} {
		if !strings.Contains(src, wantKernel) {
			t.Fatalf("MoEOpsKernelsCUSource missing paged FlashDecoding kernel %q", wantKernel)
		}
	}

	const (
		numQHeads   = 8
		numKVHeads  = 2
		headDim     = 32
		blockSize   = 16
		maxSeqLen   = 128
		totalBlocks = 64
	)
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	pool, err := NewBatchedPagedKVPool(numKVHeads, headDim, blockSize, totalBlocks, maxSeqLen)
	if err != nil {
		t.Fatalf("NewBatchedPagedKVPool: %v", err)
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			t.Fatalf("pool.Close: %v", closeErr)
		}
	}()

	seqIDs := []int64{101, 202, 303, 404}
	targetLens := []int{19, 37, 64, 91}
	batchB := len(seqIDs)

	// Build contiguous per-sequence KV caches and interleave token appends into
	// BatchedPagedKVPool so physical blocks are non-contiguous in the page pool.
	contigK := make([][]uint16, batchB)
	contigV := make([][]uint16, batchB)
	maxTarget := 0
	for b, L := range targetLens {
		contigK[b] = make([]uint16, L*kvDim)
		contigV[b] = make([]uint16, L*kvDim)
		if L > maxTarget {
			maxTarget = L
		}
	}

	// Interleave appends up to targetLens[b]-1 on host, then append the final token
	// of each sequence via AdvanceBatchStep + SimulatePagedKVAppendBF16.
	for step := 0; step < maxTarget-1; step++ {
		for b, seqID := range seqIDs {
			if step >= targetLens[b]-1 {
				continue
			}
			kTok := contigK[b][step*kvDim : (step+1)*kvDim]
			vTok := contigV[b][step*kvDim : (step+1)*kvDim]
			for d := 0; d < kvDim; d++ {
				kTok[d] = EncodeBF16(float32(((b*17+step*13+d)%19)-9) * 0.125)
				vTok[d] = EncodeBF16(float32(((b*23+step*7+d)%15)-7) * 0.125)
			}
			if err := pool.AppendTokenHost(seqID, kTok, vTok); err != nil {
				t.Fatalf("AppendTokenHost(seq=%d, step=%d): %v", seqID, step, err)
			}
		}
	}

	// Prepare the final token (at pos = targetLens[b]-1) for all B sequences and
	// append via AdvanceBatchStep + SimulatePagedKVAppendBF16.
	kNew := make([]uint16, batchB*kvDim)
	vNew := make([]uint16, batchB*kvDim)
	for b := range seqIDs {
		lastPos := targetLens[b] - 1
		kTok := contigK[b][lastPos*kvDim : (lastPos+1)*kvDim]
		vTok := contigV[b][lastPos*kvDim : (lastPos+1)*kvDim]
		for d := 0; d < kvDim; d++ {
			kTok[d] = EncodeBF16(float32(((b*17+lastPos*13+d)%19)-9) * 0.125)
			vTok[d] = EncodeBF16(float32(((b*23+lastPos*7+d)%15)-7) * 0.125)
		}
		copy(kNew[b*kvDim:(b+1)*kvDim], kTok)
		copy(vNew[b*kvDim:(b+1)*kvDim], vTok)
	}
	if err := pool.AdvanceBatchStep(seqIDs); err != nil {
		t.Fatalf("AdvanceBatchStep: %v", err)
	}

	bucketB, err := SelectPagedDecodeBucket(batchB)
	if err != nil || bucketB != 4 {
		t.Fatalf("SelectPagedDecodeBucket(%d) = %d, %v; want 4, nil", batchB, bucketB, err)
	}
	blockTable, seqLens, err := pool.BuildBlockTableAndSeqLens(seqIDs, bucketB)
	if err != nil {
		t.Fatalf("BuildBlockTableAndSeqLens: %v", err)
	}
	for b, wantLen := range targetLens {
		if int(seqLens[b]) != wantLen {
			t.Fatalf("seqLens[%d] = %d, want %d", b, seqLens[b], wantLen)
		}
	}

	if err := SimulatePagedKVAppendBF16(
		pool.KPool, pool.VPool, kNew, vNew,
		blockTable, seqLens,
		bucketB, blockSize, pool.MaxBlocksPerSeq, numKVHeads, headDim,
	); err != nil {
		t.Fatalf("SimulatePagedKVAppendBF16: %v", err)
	}

	qBatch := make([]uint16, bucketB*qDim)
	gateBatch := make([]uint16, bucketB*qDim)
	for i := range qBatch {
		qBatch[i] = EncodeBF16(float32(((i*11)%17)-8) * 0.125)
		gateBatch[i] = EncodeBF16(float32(((i*5)%13)-6) * 0.25)
	}

	for _, sw := range []int{0, 32} {
		pagedOut, err := SimulatePagedAttentionDecodeBF16(
			qBatch, pool.KPool, pool.VPool, gateBatch,
			blockTable, seqLens,
			bucketB, maxSeqLen, blockSize, pool.MaxBlocksPerSeq,
			numQHeads, numKVHeads, headDim, sw, scale,
		)
		if err != nil {
			t.Fatalf("SimulatePagedAttentionDecodeBF16(sw=%d): %v", sw, err)
		}

		for b := 0; b < batchB; b++ {
			qSeq := qBatch[b*qDim : (b+1)*qDim]
			gSeq := gateBatch[b*qDim : (b+1)*qDim]
			contigOut, err := SimulateContiguousAttentionDecodeBF16(
				qSeq, contigK[b], contigV[b], gSeq,
				targetLens[b], numQHeads, numKVHeads, headDim, sw, scale,
			)
			if err != nil {
				t.Fatalf("SimulateContiguousAttentionDecodeBF16(b=%d, sw=%d): %v", b, sw, err)
			}
			gotSeq := pagedOut[b*qDim : (b+1)*qDim]
			for d := 0; d < qDim; d++ {
				if gotSeq[d] != contigOut[d] {
					t.Fatalf("sw=%d seq %d (len=%d) elem %d bit mismatch: paged=0x%04x (%g) != contig=0x%04x (%g)",
						sw, b, targetLens[b], d, gotSeq[d], DecodeBF16(gotSeq[d]), contigOut[d], DecodeBF16(contigOut[d]))
				}
			}
		}
	}

	// Must-fail mutation gate: passing a wrong block_table_stride (MaxBlocksPerSeq + 1)
	// shifts row indexing for sequences b >= 1 and must fail parity against contiguous attention.
	wrongStride := pool.MaxBlocksPerSeq + 1
	mutatedOut, err := SimulatePagedAttentionDecodeBF16(
		qBatch, pool.KPool, pool.VPool, gateBatch,
		blockTable, seqLens,
		bucketB, maxSeqLen, blockSize, wrongStride,
		numQHeads, numKVHeads, headDim, 0, scale,
	)
	if err != nil {
		t.Fatalf("SimulatePagedAttentionDecodeBF16(wrongStride): %v", err)
	}
	wantOut, err := SimulatePagedAttentionDecodeBF16(
		qBatch, pool.KPool, pool.VPool, gateBatch,
		blockTable, seqLens,
		bucketB, maxSeqLen, blockSize, pool.MaxBlocksPerSeq,
		numQHeads, numKVHeads, headDim, 0, scale,
	)
	if err != nil {
		t.Fatalf("SimulatePagedAttentionDecodeBF16(correctStride): %v", err)
	}
	mismatchCount := 0
	for i := range wantOut {
		if mutatedOut[i] != wantOut[i] {
			mismatchCount++
		}
	}
	if mismatchCount == 0 {
		t.Fatalf("mutation control failed: wrong block_table_stride=%d produced identical output to stride=%d",
			wrongStride, pool.MaxBlocksPerSeq)
	}

	// Verify bucket padding across all 6 buckets B in {1, 2, 4, 8, 16, 32} and FreeSequence reclamation.
	for _, bkt := range PagedDecodeBucketSizes {
		if bkt < batchB {
			continue
		}
		bt, sl, err := pool.BuildBlockTableAndSeqLens(seqIDs, bkt)
		if err != nil {
			t.Fatalf("BuildBlockTableAndSeqLens(bucket=%d): %v", bkt, err)
		}
		if len(bt) != bkt*pool.MaxBlocksPerSeq || len(sl) != bkt {
			t.Fatalf("bucket %d shapes: len(bt)=%d len(sl)=%d", bkt, len(bt), len(sl))
		}
	}
	freeBefore := pool.Cache.NumFreeBlocks()
	for _, seqID := range seqIDs {
		pool.FreeSequence(seqID)
	}
	if gotFree := pool.Cache.NumFreeBlocks(); gotFree != totalBlocks || gotFree <= freeBefore {
		t.Fatalf("after FreeSequence: freeBlocks=%d (before=%d), want %d", gotFree, freeBefore, totalBlocks)
	}
}

func TestBatchedPagedModelDecoderParityAndMutation(t *testing.T) {
	cfg := BatchedPagedModelConfig{
		NumLayers:       2,
		VocabSize:       64,
		HiddenSize:      64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         16,
		NumExperts:      4,
		TopK:            2,
		MoEInterSize:    64,
		BlockSize:       4,
		TotalBlocks:     64,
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

	// Prompts of mixed lengths spanning 2 to 4 blocks (blockSize = 4).
	prompts := [][]int32{
		{3, 7, 11, 15, 19, 23},                              // len 6 (2 blocks)
		{2, 5, 8, 12, 16, 20, 24, 28, 31},                   // len 9 (3 blocks)
		{1, 4, 9, 13, 17, 21, 25, 29, 33, 37},               // len 10 (3 blocks)
		{6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54}, // len 13 (4 blocks)
	}
	batchB := len(prompts)

	// 1. Run each sequence individually at B=1 for its prompt + 3 greedy decode steps.
	const decodeSteps = 3
	wantB1Tokens := make([][]int32, batchB)
	wantB1FinalLogits := make([][]uint16, batchB)

	for b := 0; b < batchB; b++ {
		b1Pools := make([]*BatchedPagedKVPool, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			p, err := NewBatchedPagedKVPool(cfg.NumKVHeads, cfg.HeadDim, cfg.BlockSize, cfg.TotalBlocks, cfg.MaxSeqLen)
			if err != nil {
				t.Fatalf("NewBatchedPagedKVPool: %v", err)
			}
			b1Pools[l] = p
		}
		seqID := int64(500 + b)
		var curTok int32
		for step, tok := range prompts[b] {
			for l := 0; l < cfg.NumLayers; l++ {
				if err := b1Pools[l].AdvanceBatchStep([]int64{seqID}); err != nil {
					t.Fatalf("b1 AdvanceBatchStep: %v", err)
				}
			}
			bt, sl, err := b1Pools[0].BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				t.Fatalf("b1 BuildBlockTableAndSeqLens: %v", err)
			}
			outToks, _, err := SimulateBatchedPagedModelDecodeStep(
				cfg, w, b1Pools, []int32{tok}, bt, sl, 1, b1Pools[0].MaxBlocksPerSeq,
			)
			if err != nil {
				t.Fatalf("b1 prompt step %d: %v", step, err)
			}
			curTok = outToks[0]
		}
		wantB1Tokens[b] = append(wantB1Tokens[b], curTok)
		for dStep := 0; dStep < decodeSteps; dStep++ {
			for l := 0; l < cfg.NumLayers; l++ {
				if err := b1Pools[l].AdvanceBatchStep([]int64{seqID}); err != nil {
					t.Fatalf("b1 decode AdvanceBatchStep: %v", err)
				}
			}
			bt, sl, err := b1Pools[0].BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				t.Fatalf("b1 decode BuildBlockTableAndSeqLens: %v", err)
			}
			outToks, logits, err := SimulateBatchedPagedModelDecodeStep(
				cfg, w, b1Pools, []int32{curTok}, bt, sl, 1, b1Pools[0].MaxBlocksPerSeq,
			)
			if err != nil {
				t.Fatalf("b1 decode step %d: %v", dStep, err)
			}
			curTok = outToks[0]
			wantB1Tokens[b] = append(wantB1Tokens[b], curTok)
			if dStep == decodeSteps-1 {
				wantB1FinalLogits[b] = logits
			}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			if err := b1Pools[l].Close(); err != nil {
				t.Fatalf("b1Pools[%d].Close: %v", l, err)
			}
		}
	}

	// 2. Now interleave prompt tokens into a shared multi-sequence BatchedPagedKVPool
	// and run batched paged decode at B=4 across all decode steps.
	batchedPools := make([]*BatchedPagedKVPool, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		p, err := NewBatchedPagedKVPool(cfg.NumKVHeads, cfg.HeadDim, cfg.BlockSize, cfg.TotalBlocks, cfg.MaxSeqLen)
		if err != nil {
			t.Fatalf("NewBatchedPagedKVPool: %v", err)
		}
		defer func(pool *BatchedPagedKVPool) {
			if closeErr := pool.Close(); closeErr != nil {
				t.Errorf("pool.Close: %v", closeErr)
			}
		}(p)
		batchedPools[l] = p
	}

	seqIDs := []int64{901, 902, 903, 904}
	maxPromptLen := 0
	for _, p := range prompts {
		if len(p) > maxPromptLen {
			maxPromptLen = len(p)
		}
	}
	// Interleave prefix tokens (all except the last prompt token of each sequence)
	// so physical blocks are interleaved across sequences in cudakv.PagedCache.
	for step := 0; step < maxPromptLen-1; step++ {
		for b, seqID := range seqIDs {
			if step >= len(prompts[b])-1 {
				continue
			}
			for l := 0; l < cfg.NumLayers; l++ {
				if err := batchedPools[l].AdvanceBatchStep([]int64{seqID}); err != nil {
					t.Fatalf("interleaved AdvanceBatchStep: %v", err)
				}
			}
			bt, sl, err := batchedPools[0].BuildBlockTableAndSeqLens([]int64{seqID}, 1)
			if err != nil {
				t.Fatalf("interleaved BuildBlockTableAndSeqLens: %v", err)
			}
			if _, _, err := SimulateBatchedPagedModelDecodeStep(
				cfg, w, batchedPools, []int32{prompts[b][step]}, bt, sl, 1, batchedPools[0].MaxBlocksPerSeq,
			); err != nil {
				t.Fatalf("interleaved prompt step: %v", err)
			}
		}
	}

	// Process the final prompt token of all B=4 sequences together as a batch, then 3 batched decode steps.
	curBatchToks := make([]int32, batchB)
	for b := 0; b < batchB; b++ {
		curBatchToks[b] = prompts[b][len(prompts[b])-1]
	}
	gotBatchedTokens := make([][]int32, batchB)
	var finalBT, finalSL []int32
	var penultimateToks []int32

	for dStep := 0; dStep <= decodeSteps; dStep++ {
		for l := 0; l < cfg.NumLayers; l++ {
			if err := batchedPools[l].AdvanceBatchStep(seqIDs); err != nil {
				t.Fatalf("batched AdvanceBatchStep: %v", err)
			}
		}
		bt, sl, err := batchedPools[0].BuildBlockTableAndSeqLens(seqIDs, batchB)
		if err != nil {
			t.Fatalf("batched BuildBlockTableAndSeqLens: %v", err)
		}
		if dStep == decodeSteps {
			finalBT = bt
			finalSL = sl
			penultimateToks = append([]int32(nil), curBatchToks...)
		}
		nextToks, logits, err := SimulateBatchedPagedModelDecodeStep(
			cfg, w, batchedPools, curBatchToks, bt, sl, batchB, batchedPools[0].MaxBlocksPerSeq,
		)
		if err != nil {
			t.Fatalf("SimulateBatchedPagedModelDecodeStep(step=%d): %v", dStep, err)
		}
		for b := 0; b < batchB; b++ {
			gotBatchedTokens[b] = append(gotBatchedTokens[b], nextToks[b])
		}
		curBatchToks = nextToks

		if dStep == decodeSteps {
			for b := 0; b < batchB; b++ {
				gotRow := logits[b*cfg.VocabSize : (b+1)*cfg.VocabSize]
				wantRow := wantB1FinalLogits[b]
				for v := 0; v < cfg.VocabSize; v++ {
					if gotRow[v] != wantRow[v] {
						t.Fatalf("seq %d vocab %d final logit mismatch: batched=0x%04x != B1=0x%04x",
							b, v, gotRow[v], wantRow[v])
					}
				}
			}
		}
	}

	for b := 0; b < batchB; b++ {
		for s := range wantB1Tokens[b] {
			if gotBatchedTokens[b][s] != wantB1Tokens[b][s] {
				t.Fatalf("seq %d greedy token mismatch at step %d: batched=%v != B1=%v",
					b, s, gotBatchedTokens[b], wantB1Tokens[b])
			}
		}
	}

	// 3. Must-fail mutation control: wrong block_table_stride (MaxBlocksPerSeq + 1)
	// must diverge on logits from the B=1 reference.
	wrongStride := batchedPools[0].MaxBlocksPerSeq + 1
	_, mutatedLogits, err := SimulateBatchedPagedModelDecodeStep(
		cfg, w, batchedPools, penultimateToks, finalBT, finalSL, batchB, wrongStride,
	)
	if err != nil {
		t.Fatalf("SimulateBatchedPagedModelDecodeStep(wrongStride): %v", err)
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
		t.Fatalf("model mutation control failed: wrong block_table_stride=%d produced 0 logit mismatches", wrongStride)
	}
}

func TestSimulatePagedFlashDecodeSplitKVParityAndMutation(t *testing.T) {
	const (
		numQHeads     = 8
		numKVHeads    = 2
		headDim       = 128
		blockSize     = 16
		totalBlocks   = 64
		maxSeqLen     = 128
		slidingWindow = 0
		batchB        = 4
	)
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	if got := ChoosePagedFlashDecodeSplits(1, 2, 4096, 16); got != 24 {
		t.Fatalf("ChoosePagedFlashDecodeSplits(B=1, kvh=2, seq=4096) = %d, want 24", got)
	}
	if got := ChoosePagedFlashDecodeSplits(1, 2, 32768, 16); got != 48 {
		t.Fatalf("ChoosePagedFlashDecodeSplits(B=1, kvh=2, seq=32768) = %d, want 48", got)
	}

	pool, err := NewBatchedPagedKVPool(numKVHeads, headDim, blockSize, totalBlocks, maxSeqLen)
	if err != nil {
		t.Fatalf("NewBatchedPagedKVPool: %v", err)
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			t.Errorf("pool.Close: %v", closeErr)
		}
	}()

	seqIDs := []int64{301, 302, 303, 304}
	seqLens := []int{19, 37, 53, 89}
	for b, sid := range seqIDs {
		for tok := 0; tok < seqLens[b]; tok++ {
			kTok := make([]uint16, kvDim)
			vTok := make([]uint16, kvDim)
			for i := 0; i < kvDim; i++ {
				kTok[i] = EncodeBF16(float32(((b*17+tok*13+i*7)%23)-11) * 0.0625)
				vTok[i] = EncodeBF16(float32(((b*19+tok*11+i*5)%21)-10) * 0.0625)
			}
			if err := pool.AppendTokenHost(sid, kTok, vTok); err != nil {
				t.Fatalf("AppendTokenHost(b=%d, tok=%d): %v", b, tok, err)
			}
		}
	}

	bt, sl, err := pool.BuildBlockTableAndSeqLens(seqIDs, batchB)
	if err != nil {
		t.Fatalf("BuildBlockTableAndSeqLens: %v", err)
	}

	qAll := make([]uint16, batchB*qDim)
	gAll := make([]uint16, batchB*qDim)
	for i := range qAll {
		qAll[i] = EncodeBF16(float32(((i*11)%19)-9) * 0.0625)
		gAll[i] = EncodeBF16(float32(((i*7)%15)-7) * 0.125)
	}

	unsplitOut, err := SimulatePagedAttentionDecodeBF16(
		qAll, pool.KPool, pool.VPool, gAll,
		bt, sl,
		batchB, maxSeqLen, blockSize, pool.MaxBlocksPerSeq,
		numQHeads, numKVHeads, headDim, slidingWindow, scale,
	)
	if err != nil {
		t.Fatalf("SimulatePagedAttentionDecodeBF16: %v", err)
	}

	for _, numSplits := range []int{1, 2, 8} {
		splitOut, err := SimulatePagedFlashDecodeSplitKVBF16(
			qAll, pool.KPool, pool.VPool, gAll,
			bt, sl,
			batchB, maxSeqLen, blockSize, pool.MaxBlocksPerSeq,
			numQHeads, numKVHeads, headDim, slidingWindow, numSplits, scale,
		)
		if err != nil {
			t.Fatalf("SimulatePagedFlashDecodeSplitKVBF16(splits=%d): %v", numSplits, err)
		}
		var maxULP uint16
		for i := range unsplitOut {
			var diff uint16
			if splitOut[i] >= unsplitOut[i] {
				diff = splitOut[i] - unsplitOut[i]
			} else {
				diff = unsplitOut[i] - splitOut[i]
			}
			if diff > maxULP {
				maxULP = diff
			}
		}
		if maxULP > 1 {
			t.Fatalf("split-KV (splits=%d) vs unsplit parity failed: max_ulp=%d > 1", numSplits, maxULP)
		}
	}

	// Must-fail mutation control: wrong block_table_stride on split-KV path.
	wrongStride := pool.MaxBlocksPerSeq + 1
	mutatedOut, err := SimulatePagedFlashDecodeSplitKVBF16(
		qAll, pool.KPool, pool.VPool, gAll,
		bt, sl,
		batchB, maxSeqLen, blockSize, wrongStride,
		numQHeads, numKVHeads, headDim, slidingWindow, 8, scale,
	)
	if err != nil {
		t.Fatalf("SimulatePagedFlashDecodeSplitKVBF16(wrongStride): %v", err)
	}
	mismatches := 0
	for i := range unsplitOut {
		if mutatedOut[i] != unsplitOut[i] {
			mismatches++
		}
	}
	if mismatches == 0 {
		t.Fatalf("split-KV mutation control failed: wrongStride=%d produced 0 mismatches", wrongStride)
	}
}
