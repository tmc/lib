package main

import (
	"math"
	"strings"
	"testing"
)

func cosineSimilarityF32(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		normA += va * va
		normB += vb * vb
	}
	if normA <= 0 || normB <= 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

func TestPagedKVQuantizedAppendAndFlashDecode(t *testing.T) {
	if PagedKVFlashTileKV != 64 {
		t.Fatalf("PagedKVFlashTileKV = %d, want 64", PagedKVFlashTileKV)
	}
	if PagedKVFlashSharedMemBytes != 1024 {
		t.Fatalf("PagedKVFlashSharedMemBytes = %d, want 1024", PagedKVFlashSharedMemBytes)
	}

	cuSrc := PagedKVCUSource()
	for _, name := range PagedKVKernelNames() {
		if !strings.Contains(cuSrc, name) {
			t.Fatalf("PagedKVCUSource missing kernel %q", name)
		}
	}

	const (
		seqLen     = 120
		pageSize   = 16
		draftK     = 4
		numVerify  = draftK + 1 // 5 verify tokens (total 125 tokens across 8 pages)
		maxSeqLen  = 256
		numQHeads  = 8
		numKVHeads = 2
		headDim    = 64
	)

	pool, err := NewPagedKVPool(64, pageSize, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewPagedKVPool: %v", err)
	}
	seq, err := NewSequencePageTable(pool)
	if err != nil {
		t.Fatalf("NewSequencePageTable: %v", err)
	}
	fullKV, err := NewFullVerifyKV(maxSeqLen, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewFullVerifyKV: %v", err)
	}

	stride := numKVHeads * headDim
	kTok := make([]float32, stride)
	vTok := make([]float32, stride)

	for pos := 0; pos < seqLen; pos++ {
		for i := 0; i < stride; i++ {
			kRaw := float32(math.Sin(float64(pos*13+i*7)*0.31)) * 1.8
			vRaw := float32(math.Cos(float64(pos*17+i*5)*0.29))*1.2 + float32(math.Sin(float64(i*11+3)*0.19))*0.8
			// Quantize reference inputs to BF16 to match contiguous BF16 KV cache precision.
			kTok[i] = DecodeBF16(EncodeBF16(kRaw))
			vTok[i] = DecodeBF16(EncodeBF16(vRaw))
		}
		if err := seq.AppendTokens(kTok, vTok, 1); err != nil {
			t.Fatalf("seq.AppendTokens(pos=%d): %v", pos, err)
		}
		if err := fullKV.WriteCommittedToken(pos, kTok, vTok); err != nil {
			t.Fatalf("fullKV.WriteCommittedToken(pos=%d): %v", pos, err)
		}
	}

	wantPages := (seqLen + pageSize - 1) / pageSize // 8 pages for 120 tokens
	if seq.NumPages() != wantPages {
		t.Fatalf("seq.NumPages() = %d, want %d", seq.NumPages(), wantPages)
	}

	// Verify ~48.4% (48.4375%) memory reduction per unshared token vs contiguous BF16 KV cache.
	rep := pool.MemoryReport(seq)
	if math.Abs(rep.UnsharedTokenSavingsPct-48.4375) > 0.01 {
		t.Fatalf("UnsharedTokenSavingsPct = %.4f%%, want 48.4375%%", rep.UnsharedTokenSavingsPct)
	}

	// 1. Compare single-query AttendPagedFlashDecodeFP8 against contiguous BF16 attention.
	qSingle := make([]float32, numQHeads*headDim)
	for i := range qSingle {
		qSingle[i] = float32(math.Sin(float64(i*11+3)*0.07)) * 0.9
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	gotSingle, err := seq.AttendPagedFlashDecodeFP8(qSingle, scale)
	if err != nil {
		t.Fatalf("AttendPagedFlashDecodeFP8: %v", err)
	}
	wantSingle, err := fullKV.AttendVerifyMQA(qSingle, seqLen-1, 1, nil, scale)
	if err != nil {
		t.Fatalf("fullKV.AttendVerifyMQA(single): %v", err)
	}
	cosSingle := cosineSimilarityF32(gotSingle, wantSingle)
	if cosSingle <= 0.999 {
		t.Fatalf("AttendPagedFlashDecodeFP8 cosine similarity = %.6f, want > 0.999", cosSingle)
	}

	// 2. Append M = K + 1 = 5 speculative tokens and compare AttendPagedVerifyMQAFP8
	// for both linear causal and branching tree-speculative masks.
	if err := seq.BeginSpecAppend(); err != nil {
		t.Fatalf("BeginSpecAppend: %v", err)
	}
	specK := make([]float32, numVerify*stride)
	specV := make([]float32, numVerify*stride)
	for s := 0; s < numVerify; s++ {
		for i := 0; i < stride; i++ {
			kRaw := float32(math.Sin(float64((seqLen+s)*19+i*3)*0.04)) * 1.5
			vRaw := float32(math.Cos(float64((seqLen+s)*23+i*9)*0.03)) * 1.2
			specK[s*stride+i] = DecodeBF16(EncodeBF16(kRaw))
			specV[s*stride+i] = DecodeBF16(EncodeBF16(vRaw))
		}
	}
	if err := seq.AppendTokens(specK, specV, numVerify); err != nil {
		t.Fatalf("seq.AppendTokens(spec): %v", err)
	}
	if err := fullKV.AppendSpecTokens(specK, specV, numVerify); err != nil {
		t.Fatalf("fullKV.AppendSpecTokens: %v", err)
	}

	qMulti := make([]float32, numVerify*numQHeads*headDim)
	for i := range qMulti {
		qMulti[i] = float32(math.Cos(float64(i*7+5)*0.05)) * 0.85
	}

	gotCausal, err := seq.AttendPagedVerifyMQAFP8(qMulti, seqLen, numVerify, nil, scale)
	if err != nil {
		t.Fatalf("AttendPagedVerifyMQAFP8(causal): %v", err)
	}
	wantCausal, err := fullKV.AttendVerifyMQA(qMulti, seqLen, numVerify, nil, scale)
	if err != nil {
		t.Fatalf("fullKV.AttendVerifyMQA(causal): %v", err)
	}
	cosCausal := cosineSimilarityF32(gotCausal, wantCausal)
	if cosCausal <= 0.999 {
		t.Fatalf("AttendPagedVerifyMQAFP8(causal) cosine similarity = %.6f, want > 0.999", cosCausal)
	}

	treeMask := []uint16{
		0b00001,
		0b00011,
		0b00111,
		0b01001,
		0b11001,
	}
	gotTree, err := seq.AttendPagedVerifyMQAFP8(qMulti, seqLen, numVerify, treeMask, scale)
	if err != nil {
		t.Fatalf("AttendPagedVerifyMQAFP8(tree): %v", err)
	}
	wantTree, err := fullKV.AttendVerifyMQA(qMulti, seqLen, numVerify, treeMask, scale)
	if err != nil {
		t.Fatalf("fullKV.AttendVerifyMQA(tree): %v", err)
	}
	cosTree := cosineSimilarityF32(gotTree, wantTree)
	if cosTree <= 0.999 {
		t.Fatalf("AttendPagedVerifyMQAFP8(tree) cosine similarity = %.6f, want > 0.999", cosTree)
	}
}

func TestPagedKVCopyOnWriteForkAndMutationIsolation(t *testing.T) {
	const (
		prefixLen  = 40 // 2 full pages (32 tokens) + 1 partial tail page (40 % 16 = 8 tokens)
		pageSize   = 16
		numForks   = 4
		numQHeads  = 4
		numKVHeads = 2
		headDim    = 32
	)

	pool, err := NewPagedKVPool(64, pageSize, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewPagedKVPool: %v", err)
	}

	baseSeq, err := NewSequencePageTable(pool)
	if err != nil {
		t.Fatalf("NewSequencePageTable: %v", err)
	}

	stride := numKVHeads * headDim
	prefixK := make([]float32, prefixLen*stride)
	prefixV := make([]float32, prefixLen*stride)
	for pos := 0; pos < prefixLen; pos++ {
		for i := 0; i < stride; i++ {
			prefixK[pos*stride+i] = float32(math.Sin(float64(pos*11+i*3)*0.04)) * 1.5
			prefixV[pos*stride+i] = float32(math.Cos(float64(pos*13+i*5)*0.03)) * 1.3
		}
	}
	if err := baseSeq.AppendTokens(prefixK, prefixV, prefixLen); err != nil {
		t.Fatalf("baseSeq.AppendTokens: %v", err)
	}
	if baseSeq.NumPages() != 3 {
		t.Fatalf("baseSeq.NumPages() = %d, want 3 (2 full + 1 partial with 8 tokens)", baseSeq.NumPages())
	}

	// Fork the 40-token prefix across 4 concurrent sequences (baseSeq + 3 forked sequences).
	seqs := make([]*SequencePageTable, numForks)
	seqs[0] = baseSeq
	for f := 1; f < numForks; f++ {
		forked, err := baseSeq.ForkSequence()
		if err != nil {
			t.Fatalf("ForkSequence(%d): %v", f, err)
		}
		seqs[f] = forked
	}

	// Verify ForkSequence performed zero byte copies and all 3 prefix pages have refCount == 4.
	repBefore := pool.MemoryReport(seqs...)
	if repBefore.BytesCopiedOnWrite != 0 {
		t.Fatalf("BytesCopiedOnWrite after ForkSequence = %d, want 0", repBefore.BytesCopiedOnWrite)
	}
	if repBefore.PhysicalPageSavingsPct <= 70.0 {
		t.Fatalf("PhysicalPageSavingsPct after ForkSequence = %.2f%%, want > 70%%", repBefore.PhysicalPageSavingsPct)
	}
	for pIdx := 0; pIdx < 3; pIdx++ {
		pid := baseSeq.BlockTable[pIdx]
		if gotRef := pool.RefCount(pid); gotRef != numForks {
			t.Fatalf("shared page %d (phys=%d) refCount = %d, want %d", pIdx, pid, gotRef, numForks)
		}
	}

	// Now append distinct tokens to the shared partial tail page (40 % 16 = 8) on each of the 4 sequences
	// and also build an unshared ground-truth reference sequence per branch to prove zero corruption.
	refPool, err := NewPagedKVPool(64, pageSize, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewPagedKVPool(ref): %v", err)
	}
	refSeqs := make([]*SequencePageTable, numForks)

	for f := 0; f < numForks; f++ {
		tailK := make([]float32, 3*stride)
		tailV := make([]float32, 3*stride)
		for tok := 0; tok < 3; tok++ {
			for i := 0; i < stride; i++ {
				// Distinct large-magnitude values per sequence f so any cross-talk is unmistakable.
				tailK[tok*stride+i] = float32((f+1)*25+tok*5) + float32(i)*0.125
				tailV[tok*stride+i] = float32((f+1)*40-tok*7) - float32(i)*0.25
			}
		}
		if err := seqs[f].AppendTokens(tailK, tailV, 3); err != nil {
			t.Fatalf("seqs[%d].AppendTokens(tail): %v", f, err)
		}

		// Also mutate token 39 (inside the partial tail page at offset 7) with a branch-specific vector.
		mutK := make([]float32, stride)
		mutV := make([]float32, stride)
		for i := 0; i < stride; i++ {
			mutK[i] = float32((f+1)*10) + float32(i)*0.05
			mutV[i] = -float32((f+1)*15) - float32(i)*0.05
		}
		if err := seqs[f].WriteTokenAt(prefixLen-1, mutK, mutV); err != nil {
			t.Fatalf("seqs[%d].WriteTokenAt(39): %v", f, err)
		}

		// Build isolated reference sequence with identical tokens.
		refSeq, err := NewSequencePageTable(refPool)
		if err != nil {
			t.Fatalf("NewSequencePageTable(ref %d): %v", f, err)
		}
		if err := refSeq.AppendTokens(prefixK, prefixV, prefixLen); err != nil {
			t.Fatalf("refSeq[%d].AppendTokens(prefix): %v", f, err)
		}
		if err := refSeq.AppendTokens(tailK, tailV, 3); err != nil {
			t.Fatalf("refSeq[%d].AppendTokens(tail): %v", f, err)
		}
		if err := refSeq.WriteTokenAt(prefixLen-1, mutK, mutV); err != nil {
			t.Fatalf("refSeq[%d].WriteTokenAt(39): %v", f, err)
		}
		refSeqs[f] = refSeq
	}

	// Verify full prefix pages 0 and 1 are STILL shared with refCount == 4 across all 4 sequences,
	// while tail page 2 was isolated via Copy-on-Write (refCount == 1 on each sequence's tail page).
	for f := 0; f < numForks; f++ {
		if seqs[f].BlockTable[0] != baseSeq.BlockTable[0] || seqs[f].BlockTable[1] != baseSeq.BlockTable[1] {
			t.Fatalf("seq %d unexpectedly split full prefix page 0 or 1", f)
		}
		if gotRef := pool.RefCount(seqs[f].BlockTable[2]); gotRef != 1 {
			t.Fatalf("seq %d tail page (phys=%d) refCount = %d, want 1", f, seqs[f].BlockTable[2], gotRef)
		}
		for other := f + 1; other < numForks; other++ {
			if seqs[f].BlockTable[2] == seqs[other].BlockTable[2] {
				t.Fatalf("seq %d and seq %d share mutated tail page %d", f, other, seqs[f].BlockTable[2])
			}
		}
	}

	// Exactly 3 CoW splits should have occurred (the 4th sequence inherited the last reference with refCount == 1).
	repAfter := pool.MemoryReport(seqs...)
	if repAfter.CoWCopies != numForks-1 {
		t.Fatalf("CoWCopies = %d, want %d", repAfter.CoWCopies, numForks-1)
	}
	if repAfter.TotalMemorySavingsPct <= 70.0 {
		t.Fatalf("TotalMemorySavingsPct = %.2f%%, want > 70%%", repAfter.TotalMemorySavingsPct)
	}

	// Verify zero cross-sequence corruption: every token and FlashDecode output matches its isolated reference bit-for-bit.
	q := make([]float32, numQHeads*headDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i*9+1) * 0.11))
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	for f := 0; f < numForks; f++ {
		for pos := 0; pos < seqs[f].SeqLen; pos++ {
			gotK, gotV, err := seqs[f].ReadToken(pos)
			if err != nil {
				t.Fatalf("seqs[%d].ReadToken(%d): %v", f, pos, err)
			}
			wantK, wantV, err := refSeqs[f].ReadToken(pos)
			if err != nil {
				t.Fatalf("refSeqs[%d].ReadToken(%d): %v", f, pos, err)
			}
			for i := 0; i < stride; i++ {
				if gotK[i] != wantK[i] || gotV[i] != wantV[i] {
					t.Fatalf("seq %d pos %d elem %d corrupted: got (%v, %v), want (%v, %v)",
						f, pos, i, gotK[i], gotV[i], wantK[i], wantV[i])
				}
			}
		}

		gotAttn, err := seqs[f].AttendPagedFlashDecodeFP8(q, scale)
		if err != nil {
			t.Fatalf("seqs[%d].AttendPagedFlashDecodeFP8: %v", f, err)
		}
		wantAttn, err := refSeqs[f].AttendPagedFlashDecodeFP8(q, scale)
		if err != nil {
			t.Fatalf("refSeqs[%d].AttendPagedFlashDecodeFP8: %v", f, err)
		}
		for i := range gotAttn {
			if gotAttn[i] != wantAttn[i] {
				t.Fatalf("seq %d FlashDecode output mismatch at %d: got %v, want %v", f, i, gotAttn[i], wantAttn[i])
			}
		}
	}
}

func TestPagedKVSpeculativePageBoundaryRollback(t *testing.T) {
	const (
		totalPoolPages = 16
		pageSize       = 16
		initialTokens  = 12 // 12 tokens in page 0 (offsets 0..11)
		draftK         = 8
		numSpec        = draftK + 1 // 9 speculative tokens: 12 -> 21 (crosses 16-token boundary into page 1)
		accepted       = 2          // keep 2 + 1 = 3 tokens (12, 13, 14 -> new SeqLen = 15 in page 0)
		numQHeads      = 4
		numKVHeads     = 2
		headDim        = 32
	)

	pool, err := NewPagedKVPool(totalPoolPages, pageSize, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewPagedKVPool: %v", err)
	}
	seq, err := NewSequencePageTable(pool)
	if err != nil {
		t.Fatalf("NewSequencePageTable: %v", err)
	}

	stride := numKVHeads * headDim
	initK := make([]float32, initialTokens*stride)
	initV := make([]float32, initialTokens*stride)
	for pos := 0; pos < initialTokens; pos++ {
		for i := 0; i < stride; i++ {
			initK[pos*stride+i] = float32(pos+1)*0.25 + float32(i)*0.01
			initV[pos*stride+i] = float32(pos+1)*0.5 - float32(i)*0.01
		}
	}
	if err := seq.AppendTokens(initK, initV, initialTokens); err != nil {
		t.Fatalf("AppendTokens(initial): %v", err)
	}
	if seq.NumPages() != 1 || pool.UsedPages() != 1 || pool.FreePages() != totalPoolPages-1 {
		t.Fatalf("after 12 tokens: NumPages=%d UsedPages=%d FreePages=%d",
			seq.NumPages(), pool.UsedPages(), pool.FreePages())
	}

	// Start speculative append and write K+1 = 9 tokens (positions 12..20), crossing page boundary at 16.
	if err := seq.BeginSpecAppend(); err != nil {
		t.Fatalf("BeginSpecAppend: %v", err)
	}
	specK := make([]float32, numSpec*stride)
	specV := make([]float32, numSpec*stride)
	for s := 0; s < numSpec; s++ {
		for i := 0; i < stride; i++ {
			specK[s*stride+i] = float32((s+1)*10) + float32(i)*0.1
			specV[s*stride+i] = float32((s+1)*20) - float32(i)*0.1
		}
	}
	if err := seq.AppendTokens(specK, specV, numSpec); err != nil {
		t.Fatalf("AppendTokens(spec 9): %v", err)
	}
	if seq.SeqLen != 21 || seq.NumPages() != 2 || pool.UsedPages() != 2 {
		t.Fatalf("after appending 9 spec tokens (12->21): SeqLen=%d NumPages=%d UsedPages=%d, want 21, 2, 2",
			seq.SeqLen, seq.NumPages(), pool.UsedPages())
	}

	// Roll back to accepted = 2 (keeping 3 tokens: 12, 13, 14 -> SeqLen = 15, which fits in page 0).
	if err := seq.RollbackSpecAppend(accepted); err != nil {
		t.Fatalf("RollbackSpecAppend(%d): %v", accepted, err)
	}
	if err := seq.CommitSpecAppend(accepted); err != nil {
		t.Fatalf("CommitSpecAppend(%d): %v", accepted, err)
	}

	if seq.SeqLen != 15 || seq.CommittedLen != 15 {
		t.Fatalf("after rollback to accepted=2: SeqLen=%d CommittedLen=%d, want 15, 15",
			seq.SeqLen, seq.CommittedLen)
	}
	if seq.NumPages() != 1 {
		t.Fatalf("after rollback across page boundary: seq.NumPages() = %d, want 1", seq.NumPages())
	}
	if pool.UsedPages() != 1 || pool.FreePages() != totalPoolPages-1 {
		t.Fatalf("overflow page leaked: UsedPages=%d FreePages=%d, want 1, %d",
			pool.UsedPages(), pool.FreePages(), totalPoolPages-1)
	}

	// Verify that slot 15 in page 0 (rejected speculative token at index 3) was zeroed on rollback.
	tailPageID := seq.BlockTable[0]
	zeroedK, zeroedV, err := pool.ReadDequantizedToken(tailPageID, 15)
	if err != nil {
		t.Fatalf("ReadDequantizedToken(slot 15): %v", err)
	}
	for i := 0; i < stride; i++ {
		if zeroedK[i] != 0 || zeroedV[i] != 0 {
			t.Fatalf("rejected slot 15 in tail page not cleared at %d: got (%v, %v)", i, zeroedK[i], zeroedV[i])
		}
	}

	// Also verify a multi-page speculative append (15 -> 35, allocating 2 overflow pages) followed by full rollback (accepted = -1).
	if err := seq.BeginSpecAppend(); err != nil {
		t.Fatalf("BeginSpecAppend(2): %v", err)
	}
	bigSpec := make([]float32, 20*stride)
	if err := seq.AppendTokens(bigSpec, bigSpec, 20); err != nil {
		t.Fatalf("AppendTokens(20): %v", err)
	}
	if seq.NumPages() != 3 || pool.UsedPages() != 3 {
		t.Fatalf("after 20 spec tokens (15->35): NumPages=%d UsedPages=%d, want 3, 3", seq.NumPages(), pool.UsedPages())
	}
	if err := seq.RollbackSpecAppend(-1); err != nil {
		t.Fatalf("RollbackSpecAppend(-1): %v", err)
	}
	if seq.SeqLen != 15 || seq.NumPages() != 1 || pool.UsedPages() != 1 {
		t.Fatalf("after full rollback(-1): SeqLen=%d NumPages=%d UsedPages=%d, want 15, 1, 1",
			seq.SeqLen, seq.NumPages(), pool.UsedPages())
	}

	// Release sequence and verify all 16 pages are back in the free pool.
	if err := seq.Release(); err != nil {
		t.Fatalf("seq.Release(): %v", err)
	}
	if pool.UsedPages() != 0 || pool.FreePages() != totalPoolPages {
		t.Fatalf("after Release: UsedPages=%d FreePages=%d, want 0, %d",
			pool.UsedPages(), pool.FreePages(), totalPoolPages)
	}
}
