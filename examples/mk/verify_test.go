package main

import (
	"bytes"
	"math"
	"strings"
	"testing"
)

func TestTiledOnlineSoftmaxLongContext(t *testing.T) {
	if VerifyFlashTileKV != 64 {
		t.Fatalf("VerifyFlashTileKV = %d, want 64", VerifyFlashTileKV)
	}
	if VerifyFlashSharedMemBytes != 1024 {
		t.Fatalf("VerifyFlashSharedMemBytes = %d, want 1024", VerifyFlashSharedMemBytes)
	}

	cuSrc := VerifyKernelsCUSource()
	for _, name := range VerifyKernelNames() {
		if !strings.Contains(cuSrc, name) {
			t.Fatalf("VerifyKernelsCUSource missing kernel %q", name)
		}
	}

	const (
		maxSeqLen  = 16384
		numQHeads  = 8
		numKVHeads = 2
		headDim    = 32
	)

	kv, err := NewSlidingRingKV(maxSeqLen, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewSlidingRingKV: %v", err)
	}

	stride := numKVHeads * headDim
	kBuf := make([]float32, stride)
	vBuf := make([]float32, stride)
	for pos := 0; pos < maxSeqLen; pos++ {
		for i := 0; i < stride; i++ {
			kBuf[i] = float32(math.Sin(float64(pos*17+i*5)*0.013)) * 0.9
			vBuf[i] = float32(math.Cos(float64(pos*19+i*3)*0.011)) * 0.8
		}
		if err := kv.WriteToken(pos, kBuf, vBuf); err != nil {
			t.Fatalf("WriteToken(%d): %v", pos, err)
		}
	}

	q := make([]float32, numQHeads*headDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i*7+3)*0.09)) * 0.75
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	testLengths := []int{64, 513, 4096, 12289, 16384}
	for _, seqLen := range testLengths {
		queryPos := seqLen - 1
		got, err := kv.AttendTiledOnlineSoftmax(q, queryPos, scale)
		if err != nil {
			t.Fatalf("AttendTiledOnlineSoftmax(seqLen=%d): %v", seqLen, err)
		}
		want, err := kv.AttendTwoPassReference(q, queryPos, scale)
		if err != nil {
			t.Fatalf("AttendTwoPassReference(seqLen=%d): %v", seqLen, err)
		}
		var maxDiff float64
		for i := range got {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > 1e-5 {
			t.Fatalf("seqLen=%d: max abs diff between 64-tile online softmax and two-pass reference = %e, want <= 1e-5", seqLen, maxDiff)
		}
	}
}

func TestSlidingRingKVWrapAndSpeculativeRollback(t *testing.T) {
	const (
		windowSize = 2048
		basePos    = 5000 // > 2 * windowSize, exercises multiple wrap-arounds
		draftK     = 8
		numVerify  = draftK + 1 // K + 1 = 9 speculative tokens
		accepted   = 3          // 0 < accepted < K
		numQHeads  = 4
		numKVHeads = 2
		headDim    = 16
	)

	ring, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewSlidingRingKV: %v", err)
	}

	stride := numKVHeads * headDim
	kVec := make([]float32, stride)
	vVec := make([]float32, stride)

	// Write `basePos` committed tokens, wrapping around the 2048-entry ring multiple times.
	for pos := 0; pos < basePos; pos++ {
		for i := 0; i < stride; i++ {
			kVec[i] = float32(pos*100+i) * 0.001
			vVec[i] = float32(pos*200+i) * 0.001
		}
		if err := ring.WriteToken(pos, kVec, vVec); err != nil {
			t.Fatalf("WriteToken(%d): %v", pos, err)
		}
	}
	if ring.CommittedPos != basePos {
		t.Fatalf("CommittedPos = %d, want %d", ring.CommittedPos, basePos)
	}

	// Snapshot entire ring state before speculative step.
	beforeK := append([]float32(nil), ring.K...)
	beforeV := append([]float32(nil), ring.V...)
	beforeTags := append([]int(nil), ring.SlotPosTag...)

	q := make([]float32, numQHeads*headDim)
	for i := range q {
		q[i] = float32(math.Cos(float64(i)*0.17)) * 0.5
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	attnBeforeSpec, err := ring.AttendTiledOnlineSoftmax(q, basePos-1, scale)
	if err != nil {
		t.Fatalf("AttendTiledOnlineSoftmax before spec: %v", err)
	}

	// Start speculative step and write K + 1 = 9 tokens at [basePos .. basePos + 8].
	ring.BeginSpecStep()
	specK := make([][]float32, numVerify)
	specV := make([][]float32, numVerify)
	for s := 0; s < numVerify; s++ {
		sk := make([]float32, stride)
		sv := make([]float32, stride)
		for i := 0; i < stride; i++ {
			sk[i] = -50.0 - float32(s*100+i)
			sv[i] = -90.0 - float32(s*100+i)
		}
		specK[s] = sk
		specV[s] = sv
		if err := ring.WriteToken(basePos+s, sk, sv); err != nil {
			t.Fatalf("spec WriteToken(%d): %v", basePos+s, err)
		}
	}
	if len(ring.UndoLog) != numVerify {
		t.Fatalf("len(UndoLog) = %d, want %d", len(ring.UndoLog), numVerify)
	}

	// Partial acceptance: accepted = 3 (tokens 0..3 kept, tokens 4..8 rolled back).
	if err := ring.RollbackSpecStep(accepted); err != nil {
		t.Fatalf("RollbackSpecStep(%d): %v", accepted, err)
	}
	if err := ring.CommitSpecStep(accepted); err != nil {
		t.Fatalf("CommitSpecStep(%d): %v", accepted, err)
	}

	wantCommitted := basePos + accepted + 1
	if ring.CommittedPos != wantCommitted {
		t.Fatalf("CommittedPos after commit = %d, want %d", ring.CommittedPos, wantCommitted)
	}

	// Verify kept slots [0 .. accepted] contain the new speculative KV data.
	for s := 0; s <= accepted; s++ {
		physSlot := (basePos + s) % windowSize
		tag, gotK, gotV, err := ring.ReadSlot(physSlot)
		if err != nil {
			t.Fatalf("ReadSlot(%d): %v", physSlot, err)
		}
		if tag != basePos+s {
			t.Fatalf("kept slot %d tag = %d, want %d", physSlot, tag, basePos+s)
		}
		for i := 0; i < stride; i++ {
			if gotK[i] != specK[s][i] || gotV[i] != specV[s][i] {
				t.Fatalf("kept slot %d mismatch at %d", physSlot, i)
			}
		}
	}

	// Verify rolled-back slots [accepted + 1 .. draftK] were restored bit-exactly to their pre-speculative contents.
	for s := accepted + 1; s < numVerify; s++ {
		physSlot := (basePos + s) % windowSize
		tag, gotK, gotV, err := ring.ReadSlot(physSlot)
		if err != nil {
			t.Fatalf("ReadSlot(%d): %v", physSlot, err)
		}
		wantTag := beforeTags[physSlot]
		if tag != wantTag {
			t.Fatalf("rolled-back slot %d tag = %d, want restored tag %d", physSlot, tag, wantTag)
		}
		off := physSlot * stride
		for i := 0; i < stride; i++ {
			if gotK[i] != beforeK[off+i] || gotV[i] != beforeV[off+i] {
				t.Fatalf("rolled-back slot %d not restored bit-exactly at element %d: got (%v, %v), want (%v, %v)",
					physSlot, i, gotK[i], gotV[i], beforeK[off+i], beforeV[off+i])
			}
		}
	}

	// Also verify full rollback (accepted = -1) restores attention output bit-exactly.
	attnBeforeSecond, err := ring.AttendTiledOnlineSoftmax(q, wantCommitted-1, scale)
	if err != nil {
		t.Fatalf("AttendTiledOnlineSoftmax: %v", err)
	}
	ring.BeginSpecStep()
	for s := 0; s < numVerify; s++ {
		if err := ring.WriteToken(wantCommitted+s, specK[s], specV[s]); err != nil {
			t.Fatalf("second spec WriteToken: %v", err)
		}
	}
	if err := ring.RollbackSpecStep(-1); err != nil {
		t.Fatalf("RollbackSpecStep(-1): %v", err)
	}
	ring.inSpecStep = false
	attnAfterFullRollback, err := ring.AttendTiledOnlineSoftmax(q, wantCommitted-1, scale)
	if err != nil {
		t.Fatalf("AttendTiledOnlineSoftmax after full rollback: %v", err)
	}
	for i := range attnBeforeSecond {
		if attnAfterFullRollback[i] != attnBeforeSecond[i] {
			t.Fatalf("mismatch at %d after full rollback", i)
		}
	}
	if len(attnBeforeSpec) != numQHeads*headDim {
		t.Fatalf("attnBeforeSpec len = %d, want %d", len(attnBeforeSpec), numQHeads*headDim)
	}
}

func TestVerifyMQACausalAndTreeMask(t *testing.T) {
	const (
		basePos    = 120
		draftK     = 4
		numVerify  = draftK + 1 // 5 verify tokens
		maxSeqLen  = 256
		numQHeads  = 8
		numKVHeads = 2
		headDim    = 16
	)

	fullKV, err := NewFullVerifyKV(maxSeqLen, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewFullVerifyKV: %v", err)
	}
	seqRingKV, err := NewSlidingRingKV(maxSeqLen, numKVHeads, headDim)
	if err != nil {
		t.Fatalf("NewSlidingRingKV: %v", err)
	}

	stride := numKVHeads * headDim
	kTok := make([]float32, stride)
	vTok := make([]float32, stride)
	for pos := 0; pos < basePos; pos++ {
		for i := 0; i < stride; i++ {
			kTok[i] = float32(math.Sin(float64(pos*7+i*3)*0.05)) * 0.7
			vTok[i] = float32(math.Cos(float64(pos*11+i*5)*0.04)) * 0.8
		}
		if err := fullKV.WriteCommittedToken(pos, kTok, vTok); err != nil {
			t.Fatalf("WriteCommittedToken(%d): %v", pos, err)
		}
		if err := seqRingKV.WriteToken(pos, kTok, vTok); err != nil {
			t.Fatalf("seqRingKV.WriteToken(%d): %v", pos, err)
		}
	}

	specK := make([]float32, numVerify*stride)
	specV := make([]float32, numVerify*stride)
	for s := 0; s < numVerify; s++ {
		for i := 0; i < stride; i++ {
			specK[s*stride+i] = float32(math.Sin(float64((basePos+s)*9+i)*0.06)) * 0.9
			specV[s*stride+i] = float32(math.Cos(float64((basePos+s)*13+i)*0.05)) * 0.6
		}
		if err := seqRingKV.WriteToken(basePos+s, specK[s*stride:(s+1)*stride], specV[s*stride:(s+1)*stride]); err != nil {
			t.Fatalf("seqRingKV.WriteToken(%d): %v", basePos+s, err)
		}
	}
	if err := fullKV.AppendSpecTokens(specK, specV, numVerify); err != nil {
		t.Fatalf("AppendSpecTokens: %v", err)
	}

	q := make([]float32, numVerify*numQHeads*headDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i*5+1)*0.08)) * 0.65
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// 1. Standard linear causal mask (nil treeMask): must agree bit-exactly with
	// sequential single-token tiled online softmax at each position basePos + qIdx.
	mqaCausal, err := fullKV.AttendVerifyMQA(q, basePos, numVerify, nil, scale)
	if err != nil {
		t.Fatalf("AttendVerifyMQA(causal): %v", err)
	}

	qPerTok := numQHeads * headDim
	for qIdx := 0; qIdx < numVerify; qIdx++ {
		qSlice := q[qIdx*qPerTok : (qIdx+1)*qPerTok]
		seqOut, err := seqRingKV.AttendTiledOnlineSoftmax(qSlice, basePos+qIdx, scale)
		if err != nil {
			t.Fatalf("AttendTiledOnlineSoftmax(%d): %v", basePos+qIdx, err)
		}
		mqaSlice := mqaCausal[qIdx*qPerTok : (qIdx+1)*qPerTok]
		for i := 0; i < qPerTok; i++ {
			if mqaSlice[i] != seqOut[i] {
				t.Fatalf("causal MQA vs sequential single-token mismatch at qIdx=%d elem=%d: got %v, want %v",
					qIdx, i, mqaSlice[i], seqOut[i])
			}
		}
	}

	// 2. Branching tree-speculative mask (`uint16`):
	//   node 0: root (0b00001)
	//   node 1: child of 0 (0b00011)
	//   node 2: child of 1 (0b00111)
	//   node 3: sibling branch child of 0 (0b01001) -> attends to 0 and 3, NOT 1 or 2!
	//   node 4: child of 3 (0b11001) -> attends to 0, 3, and 4, NOT 1 or 2!
	treeMask := []uint16{
		0b00001,
		0b00011,
		0b00111,
		0b01001,
		0b11001,
	}
	mqaTree, err := fullKV.AttendVerifyMQA(q, basePos, numVerify, treeMask, scale)
	if err != nil {
		t.Fatalf("AttendVerifyMQA(tree): %v", err)
	}

	// Nodes 0, 1, 2 have identical ancestor masks to linear causal; must match bit-exactly.
	for qIdx := 0; qIdx <= 2; qIdx++ {
		for i := 0; i < qPerTok; i++ {
			got := mqaTree[qIdx*qPerTok+i]
			want := mqaCausal[qIdx*qPerTok+i]
			if got != want {
				t.Fatalf("tree node %d elem %d = %v, want linear match %v", qIdx, i, got, want)
			}
		}
	}

	// Perturb KV at tree node 1 and node 2; verify that branch nodes 3 and 4 are completely invariant to nodes 1 & 2.
	for i := 0; i < stride; i++ {
		fullKV.V[(basePos+1)*stride+i] += 1000.0
		fullKV.V[(basePos+2)*stride+i] -= 1000.0
	}
	mqaTreePerturbed, err := fullKV.AttendVerifyMQA(q, basePos, numVerify, treeMask, scale)
	if err != nil {
		t.Fatalf("AttendVerifyMQA(tree perturbed): %v", err)
	}
	for _, branchIdx := range []int{0, 3, 4} {
		for i := 0; i < qPerTok; i++ {
			got := mqaTreePerturbed[branchIdx*qPerTok+i]
			want := mqaTree[branchIdx*qPerTok+i]
			if got != want {
				t.Fatalf("branch node %d leaked sibling KV from nodes 1/2 at elem %d: got %v, want %v",
					branchIdx, i, got, want)
			}
		}
	}
}

func TestWholeStepSpecControllerAndFaultLatch(t *testing.T) {
	const (
		draftK        = 6
		numVerify     = draftK + 1
		vocabSize     = 64
		hiddenDim     = 32
		numRingLayers = 3
		numFullLayers = 1
		windowSize    = 256
		maxSeqLen     = 512
		numQHeads     = 4
		numKVHeads    = 2
		headDim       = 16
	)

	// Pass nil tapLayers to verify default [N-3, N-2, N-1] = [1, 2, 3].
	ctrl, err := NewWholeStepSpecController(
		draftK, vocabSize, hiddenDim,
		numRingLayers, numFullLayers,
		windowSize, maxSeqLen,
		numQHeads, numKVHeads, headDim,
		nil,
	)
	if err != nil {
		t.Fatalf("NewWholeStepSpecController: %v", err)
	}
	wantTaps := []int{1, 2, 3}
	if len(ctrl.Tap.TapLayers) != len(wantTaps) {
		t.Fatalf("TapLayers = %v, want %v", ctrl.Tap.TapLayers, wantTaps)
	}
	for i, v := range wantTaps {
		if ctrl.Tap.TapLayers[i] != v {
			t.Fatalf("TapLayers[%d] = %d, want %d", i, ctrl.Tap.TapLayers[i], v)
		}
	}

	stride := numKVHeads * headDim
	basePos := 40
	kTok := make([]float32, stride)
	vTok := make([]float32, stride)
	for pos := 0; pos < basePos; pos++ {
		for i := 0; i < stride; i++ {
			kTok[i] = float32(pos+i) * 0.01
			vTok[i] = float32(pos*2+i) * 0.01
		}
		for _, r := range ctrl.RingLayers {
			if err := r.WriteToken(pos, kTok, vTok); err != nil {
				t.Fatalf("ring WriteToken: %v", err)
			}
		}
		for _, f := range ctrl.FullLayers {
			if err := f.WriteCommittedToken(pos, kTok, vTok); err != nil {
				t.Fatalf("full WriteCommittedToken: %v", err)
			}
		}
	}
	ctrl.CommittedPos = basePos

	// Begin speculative step across all layers and capture distinct tap values per verify row.
	for _, r := range ctrl.RingLayers {
		r.BeginSpecStep()
		for s := 0; s < numVerify; s++ {
			if err := r.WriteToken(basePos+s, kTok, vTok); err != nil {
				t.Fatalf("spec ring WriteToken: %v", err)
			}
		}
	}
	specKV := make([]float32, numVerify*stride)
	for _, f := range ctrl.FullLayers {
		if err := f.AppendSpecTokens(specKV, specKV, numVerify); err != nil {
			t.Fatalf("AppendSpecTokens: %v", err)
		}
	}

	for l := 0; l < ctrl.NumLayers; l++ {
		layerHid := make([]float32, numVerify*hiddenDim)
		for tok := 0; tok < numVerify; tok++ {
			for d := 0; d < hiddenDim; d++ {
				layerHid[tok*hiddenDim+d] = float32(tok*1000 + l*100 + d)
			}
		}
		if _, err := ctrl.Tap.CaptureLayer(l, numVerify, layerHid); err != nil {
			t.Fatalf("CaptureLayer(%d): %v", l, err)
		}
	}

	draftTokens := []int32{10, 11, 12, 13, 14, 15}
	wantAccepted := 4
	wantBonus := int32(42)

	targetLogits := make([]float32, numVerify*vocabSize)
	for r := 0; r < numVerify; r++ {
		for v := 0; v < vocabSize; v++ {
			targetLogits[r*vocabSize+v] = -5.0
		}
		if r < wantAccepted {
			targetLogits[r*vocabSize+int(draftTokens[r])] = 20.0
		} else if r == wantAccepted {
			targetLogits[r*vocabSize+int(wantBonus)] = 20.0
		} else {
			targetLogits[r*vocabSize+59] = 20.0
		}
	}

	res, err := ctrl.ExecuteStep(draftTokens, targetLogits, make([]int32, ctrl.NumLayers))
	if err != nil {
		t.Fatalf("ExecuteStep: %v", err)
	}
	if res.Halted {
		t.Fatalf("unexpected Halted=true on clean step")
	}
	if res.AcceptedCount != wantAccepted {
		t.Fatalf("AcceptedCount = %d, want %d", res.AcceptedCount, wantAccepted)
	}
	if res.BonusToken != wantBonus {
		t.Fatalf("BonusToken = %d, want %d", res.BonusToken, wantBonus)
	}
	if res.SelectedTapRow != wantAccepted {
		t.Fatalf("SelectedTapRow = %d, want %d", res.SelectedTapRow, wantAccepted)
	}
	if res.CommittedPosAfter != basePos+wantAccepted+1 {
		t.Fatalf("CommittedPosAfter = %d, want %d", res.CommittedPosAfter, basePos+wantAccepted+1)
	}
	if ctrl.FullLayers[0].CommittedLen != basePos+wantAccepted+1 {
		t.Fatalf("FullVerifyKV CommittedLen = %d, want %d", ctrl.FullLayers[0].CommittedLen, basePos+wantAccepted+1)
	}
	if len(res.NextDraftTokens) != draftK {
		t.Fatalf("NextDraftTokens len = %d, want %d", len(res.NextDraftTokens), draftK)
	}

	// Verify that ForwardedTap came from row `wantAccepted` across tap layers [1, 2, 3].
	for slotIdx, layerIdx := range wantTaps {
		for d := 0; d < hiddenDim; d++ {
			got := res.ForwardedTap[slotIdx*hiddenDim+d]
			want := float32(wantAccepted*1000 + layerIdx*100 + d)
			if got != want {
				t.Fatalf("ForwardedTap[slot=%d, d=%d] = %v, want %v", slotIdx, d, got, want)
			}
		}
	}

	// Verify whole-step CUDA graph plan has 0 host sync points and includes all kernel families.
	plan, err := ctrl.BuildSpecGraphPlan()
	if err != nil {
		t.Fatalf("BuildSpecGraphPlan: %v", err)
	}
	if plan.HostSyncPoints != 0 {
		t.Fatalf("HostSyncPoints = %d, want 0", plan.HostSyncPoints)
	}
	if plan.MaxSharedMemB != VerifyFlashSharedMemBytes {
		t.Fatalf("MaxSharedMemB = %d, want %d", plan.MaxSharedMemB, VerifyFlashSharedMemBytes)
	}

	// Verify sticky fault latch halts step and rolls back all speculative writes without advancing CommittedPos.
	posBeforeFault := ctrl.CommittedPos
	for _, r := range ctrl.RingLayers {
		r.BeginSpecStep()
		for s := 0; s < numVerify; s++ {
			if err := r.WriteToken(posBeforeFault+s, kTok, vTok); err != nil {
				t.Fatalf("fault step ring WriteToken: %v", err)
			}
		}
	}
	for _, f := range ctrl.FullLayers {
		if err := f.AppendSpecTokens(specKV, specKV, numVerify); err != nil {
			t.Fatalf("fault step AppendSpecTokens: %v", err)
		}
	}
	faults := []int32{0, 0, 1, 0} // fault on layer 2
	faultRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, faults)
	if err != nil {
		t.Fatalf("ExecuteStep(fault): %v", err)
	}
	if !faultRes.Halted || faultRes.FirstFaultLayer != 2 {
		t.Fatalf("expected Halted=true FirstFaultLayer=2, got Halted=%v FirstFaultLayer=%d",
			faultRes.Halted, faultRes.FirstFaultLayer)
	}
	if ctrl.CommittedPos != posBeforeFault {
		t.Fatalf("CommittedPos advanced on faulted step: got %d, want %d", ctrl.CommittedPos, posBeforeFault)
	}

	// Verify sticky behavior: subsequent step with all-zero layerFaults still stays halted.
	stickyRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, make([]int32, ctrl.NumLayers))
	if err != nil {
		t.Fatalf("ExecuteStep(sticky): %v", err)
	}
	if !stickyRes.Halted {
		t.Fatalf("expected sticky fault latch to remain halted")
	}

	// Verify `mk verify` CLI subcommand execution.
	var stdout, stderr bytes.Buffer
	if err := runVerifyCmd([]string{"-seq-len", "16384", "-window", "2048", "-draft-k", "8"}, &stdout, &stderr); err != nil {
		t.Fatalf("runVerifyCmd failed: %v (stderr=%s)", err, stderr.String())
	}
	outStr := stdout.String()
	for _, expected := range []string{
		"Sequence Length        : 16384",
		"Sliding Ring Window    : 2048 (wraps=8)",
		"FlashDecode Tile Width : 64 KV positions (1024 B fixed shared memory)",
		"bit_exact=true",
		"host_sync_points=0",
	} {
		if !strings.Contains(outStr, expected) {
			t.Fatalf("CLI output missing %q:\n%s", expected, outStr)
		}
	}
}
