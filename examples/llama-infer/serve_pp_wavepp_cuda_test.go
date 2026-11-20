//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/tmc/fuzztape/budget"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const ppWavePPNativeEnv = "CUDA_PP_WAVEPP_NATIVE"

func TestServePPWavePPGateClosed(t *testing.T) {
	if os.Getenv(ppWavePPNativeEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppWavePPNativeEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppWavePPNativeEnv, os.Getenv(ppWavePPNativeEnv))
	}
}

type ppTestRowCapDevice struct {
	stepDevice
	maxPromptRows int
}

func (d ppTestRowCapDevice) promptRows(limit int) int {
	limit = d.stepDevice.promptRows(limit)
	if d.maxPromptRows > 0 && d.maxPromptRows < limit {
		return d.maxPromptRows
	}
	return limit
}

func firstTokenDivergence(a, b []int32) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) != len(b) {
		return n
	}
	return -1
}

type ppParitySummary struct {
	matched int
	total   int
	diffs   []string
}

func comparePromptOutputs(refName, gotName string, ref, got [][]int32) ppParitySummary {
	sum := ppParitySummary{total: len(ref)}
	for i := range ref {
		pos := firstTokenDivergence(ref[i], got[i])
		if pos < 0 {
			sum.matched++
			continue
		}
		var rTok, gTok int32
		if pos < len(ref[i]) {
			rTok = ref[i][pos]
		}
		if pos < len(got[i]) {
			gTok = got[i][pos]
		}
		sum.diffs = append(sum.diffs, fmt.Sprintf("prompt[%d] firstDivPos=%d (%s=%d vs %s=%d)", i, pos, refName, rTok, gotName, gTok))
	}
	return sum
}

func runServeLoopBatchedChunked(t *testing.T, ctx context.Context, dev stepDevice, slots, maxSeqLen int, prompts [][]int32, decodeTokens int, cancelPromptIndices map[int]bool) (outputs [][]int32, canceledCount int) {
	t.Helper()
	var loop serveLoop
	loop.initLoop(dev, slots)
	loop.maxSeqLen = maxSeqLen
	loop.eos = func(int32) bool { return false }
	loop.promptTokens = func(st *continuousbatch.State) ([]int32, error) {
		return st.PromptTokenIDs, nil
	}

	outputs = make([][]int32, len(prompts))
	// Process prompts in concurrent waves of size min(slots, 2) so multiple
	// prompts share steps and chunks interleave with decoding sequences.
	waveSize := min(slots, 2)
	for base := 0; base < len(prompts); base += waveSize {
		end := min(base+waveSize, len(prompts))
		var reqs []continuousbatch.PrefillRequest
		var states []*continuousbatch.State
		var idxs []int
		var cancelFns []context.CancelFunc

		for i := base; i < end; i++ {
			st := &continuousbatch.State{
				ID:             fmt.Sprintf("p%d", i),
				PromptTokenIDs: prompts[i],
			}
			rctx := ctx
			if cancelPromptIndices[i] {
				var cf context.CancelFunc
				rctx, cf = context.WithCancel(ctx)
				cancelFns = append(cancelFns, cf)
			}
			reqs = append(reqs, continuousbatch.PrefillRequest{Context: rctx, State: st})
			states = append(states, st)
			idxs = append(idxs, i)
		}

		// If this wave includes a mid-wave cancellation, run chunk 1 then cancel
		// its context before chunk 2 drains.
		type resSlot struct {
			res continuousbatch.Result
		}
		got := make([]resSlot, len(reqs))
		doneCh := make(chan int, len(reqs))
		loop.StartPrefill(reqs, func(j int, r continuousbatch.Result) {
			got[j] = resSlot{res: r}
			doneCh <- j
		})
		if len(cancelFns) > 0 {
			// Cancel immediately after enqueueing so the prompt is dropped either
			// before chunk 1 or between chunked prefill steps (mid-wave).
			for _, cf := range cancelFns {
				cf()
			}
		}
		for range len(reqs) {
			select {
			case <-doneCh:
			case <-ctx.Done():
				t.Fatalf("wave %d timed out waiting for prefill: %v", base, ctx.Err())
			}
		}

		var liveStates []*continuousbatch.State
		var liveIdxs []int
		for j, r := range got {
			idx := idxs[j]
			if cancelPromptIndices[idx] {
				if r.res.Err != nil {
					canceledCount++
				} else {
					// Completed before cancel fired; release cleanly.
					loop.Release(states[j])
					outputs[idx] = []int32{r.res.Token.ID}
				}
				continue
			}
			if r.res.Err != nil {
				t.Fatalf("wave %d prompt %d prefill err: %v", base, idx, r.res.Err)
			}
			outputs[idx] = make([]int32, 0, decodeTokens)
			outputs[idx] = append(outputs[idx], r.res.Token.ID)
			states[j].Current = r.res.Token.ID
			states[j].Generated = 1
			liveStates = append(liveStates, states[j])
			liveIdxs = append(liveIdxs, idx)
		}

		for step := 1; step < decodeTokens && len(liveStates) > 0; step++ {
			dres := loop.DecodeBatch(ctx, liveStates)
			for j, r := range dres {
				if r.Err != nil {
					t.Fatalf("wave %d prompt %d decode step %d err: %v", base, liveIdxs[j], step, r.Err)
				}
				outputs[liveIdxs[j]] = append(outputs[liveIdxs[j]], r.Token.ID)
				liveStates[j].Current = r.Token.ID
				liveStates[j].Generated++
			}
		}
		for _, st := range liveStates {
			loop.Release(st)
		}
	}
	loop.stop()
	return outputs, canceledCount
}

// TestServePPWavePPNative qualifies Phase B on GB10: P=2 stages on one GB10
// with independent unequal per-stage KV pools ([0,6) and [6,16)), admitted
// through examples/internal/wavepp with live invariant checks and budget.Ledger
// leak detection.
//
// Claim scope: correctness only (parity judged against measured P=1 A/A
// spread, prefix reuse, mid-wave cancellations, cross-stage eviction +
// monotone reconciliation, GPU stage-1 pool corruption negative control, and
// zero-leak drain). Single-GPU GB10 cannot show multi-GPU throughput; no
// speedup claim is made.
func TestServePPWavePPNative(t *testing.T) {
	dev := requirePPNativeEnv(t, ppWavePPNativeEnv)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	modelDir := os.Getenv("LLAMA_PP_MODEL1")
	if modelDir == "" {
		modelDir = filepath.Join(home, "models", "Llama-3.2-1B-Instruct")
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Fatalf("native gate enabled but model missing at %s: %v", modelDir, err)
	}

	const (
		slots        = 4
		maxSeqLen    = 2048
		decodeTokens = 32
		numPrompts   = 8
		prefixLen    = 128 // 8 blocks of 16 tokens
		suffixLen    = 16
	)

	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen
	if cfg.NumHiddenLayers < 16 {
		t.Fatalf("expected >= 16 layers for unequal split, got %d", cfg.NumHiddenLayers)
	}

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	// Build 8 shared-prefix prompts (128 shared prefix tokens + 16 distinct suffix tokens = 144 tokens).
	systemPrefix := make([]int32, prefixLen)
	systemPrefix[0] = int32(cfg.BOSTokenID)
	for i := 1; i < prefixLen; i++ {
		systemPrefix[i] = int32(200 + (i*17)%2000)
	}
	prompts := make([][]int32, numPrompts)
	for p := range numPrompts {
		sfx := make([]int32, suffixLen)
		for j := range suffixLen {
			sfx[j] = int32(1000 + p*31 + j*7)
		}
		prompts[p] = append(slices.Clone(systemPrefix), sfx...)
	}

	makeSnapshot := func(prefixOn bool, promptRows int) *servesettings.Snapshot {
		t.Helper()
		m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
			"serve.weight_dtype":         "bf16",
			"serve.cublaslt_autotune":    false,
			"serve.megakernel":           false,
			"serve.eager":                false,
			"serve.max_active":           slots,
			"serve.slots":                slots,
			"serve.prefix_cache":         prefixOn,
			"serve.prompt_rows_per_step": promptRows,
		}})
		if err != nil {
			t.Fatalf("servesettings: %v", err)
		}
		return m.Snapshot()
	}

	// Single-stage P=1 helper using serveBackend-equivalent unsplit serveStep + serveLoop.
	// When maxPromptRows > 0, ppTestRowCapDevice caps even prefill-only steps to
	// maxPromptRows (since serve.prompt_rows_per_step only caps mixed steps).
	runP1Sequential := func(t *testing.T, prefixOn bool, maxPromptRows int) [][]int32 {
		t.Helper()
		snap := makeSnapshot(prefixOn, maxPromptRows)
		unsplit, err := newServeStepWithSettings(dev, nil, w, cfg, slots, snap)
		if err != nil {
			t.Fatalf("newServeStep(P=1): %v", err)
		}
		defer unsplit.close()
		var d stepDevice = &ppTestUnsplitDevice{step: unsplit, snapshot: snap}
		if maxPromptRows > 0 && maxPromptRows < 512 {
			d = ppTestRowCapDevice{stepDevice: d, maxPromptRows: maxPromptRows}
		}
		return runServeLoopGreedy(t, d, slots, maxSeqLen, prompts, decodeTokens)
	}

	runP1Batched := func(t *testing.T, promptRows int) [][]int32 {
		t.Helper()
		snap := makeSnapshot(false, promptRows)
		unsplit, err := newServeStepWithSettings(dev, nil, w, cfg, slots, snap)
		if err != nil {
			t.Fatalf("newServeStep(P=1 batched): %v", err)
		}
		defer unsplit.close()
		out, _ := runServeLoopBatchedChunked(t, ctx, &ppTestUnsplitDevice{step: unsplit, snapshot: snap}, slots, maxSeqLen, prompts, decodeTokens, nil)
		return out
	}

	// -------------------------------------------------------------------------
	// 1. Condition (2): A/A spread measurement — P=1 vs P=1 (3 runs each),
	//    across alone (144-row), alone-128+16 (same suffix tile shape as a
	//    128-token prefix hit), and batched+chunked (prompt_rows_per_step=32).
	// -------------------------------------------------------------------------
	var p1SeqRuns [3][][]int32
	var p1Split128Runs [3][][]int32
	var p1BatchRuns [3][][]int32
	t.Run("AA_Baseline_P1_vs_P1", func(t *testing.T) {
		for r := range 3 {
			p1SeqRuns[r] = runP1Sequential(t, false, 512)
			p1Split128Runs[r] = runP1Sequential(t, false, 128)
			p1BatchRuns[r] = runP1Batched(t, 32)
		}
		for r := 1; r < 3; r++ {
			sSeq := comparePromptOutputs("p1-seq-0", fmt.Sprintf("p1-seq-%d", r), p1SeqRuns[0], p1SeqRuns[r])
			t.Logf("A/A P=1 sequential(512) run 0 vs run %d: %d/%d exact (diffs=%v)", r, sSeq.matched, sSeq.total, sSeq.diffs)
			s128 := comparePromptOutputs("p1-128-0", fmt.Sprintf("p1-128-%d", r), p1Split128Runs[0], p1Split128Runs[r])
			t.Logf("A/A P=1 sequential(128+16) run 0 vs run %d: %d/%d exact (diffs=%v)", r, s128.matched, s128.total, s128.diffs)
			sBatch := comparePromptOutputs("p1-batch-0", fmt.Sprintf("p1-batch-%d", r), p1BatchRuns[0], p1BatchRuns[r])
			t.Logf("A/A P=1 batched+chunked(32) run 0 vs run %d: %d/%d exact (diffs=%v)", r, sBatch.matched, sBatch.total, sBatch.diffs)
		}
		seqVs128 := comparePromptOutputs("p1-seq512", "p1-seq128", p1SeqRuns[0], p1Split128Runs[0])
		t.Logf("A/A P=1 alone(144) vs alone(128+16) tile-shape spread: %d/%d identical, %d/%d changed (%v)",
			seqVs128.matched, seqVs128.total, len(seqVs128.diffs), seqVs128.total, seqVs128.diffs)
		aloneVsBatched := comparePromptOutputs("p1-seq512", "p1-batch32", p1SeqRuns[0], p1BatchRuns[0])
		t.Logf("A/A P=1 alone(144) vs batched+chunked(32) BF16 spread: %d/%d identical, %d/%d changed (%v)",
			aloneVsBatched.matched, aloneVsBatched.total, len(aloneVsBatched.diffs), aloneVsBatched.total, aloneVsBatched.diffs)
	})

	// Helper to build an unequal P=2 servePPStep ([0,6) and [6,L)) with WavePP
	// admission, independent per-stage GPU KV pools, live invariant checks, and
	// budget.Ledger tracking.
	newP2WavePP := func(t *testing.T, snap *servesettings.Snapshot, multiBlock bool) (*servePPStep, *budget.Ledger) {
		t.Helper()
		ranges := []serveLayerRange{{0, 6}, {6, cfg.NumHiddenLayers}}
		devs := []*cuda.Device{dev, dev}
		weights := []*GPUModelWeights{w, w}
		pp, err := newServePPStepWithStages(devs, weights, nil, cfg, slots, snap, ranges)
		if err != nil {
			t.Fatalf("newServePPStepWithStages: %v", err)
		}
		ledger := new(budget.Ledger)
		if err := pp.enableWavePP(nil, servePPWavePPConfig{
			StageBlocks:     []int{96, 64}, // unequal per-stage pool capacities (6 layers vs 10 layers)
			StageFloors:     []int{1, 1},
			BlockSize:       servePrefixBlockTokens,
			MultiBlockNodes: multiBlock,
			DebugInvariants: true,
			Ledger:          ledger,
		}); err != nil {
			_ = pp.close()
			t.Fatalf("enableWavePP: %v", err)
		}
		return pp, ledger
	}

	assertCleanDrain := func(t *testing.T, pp *servePPStep, ledger *budget.Ledger) {
		t.Helper()
		if err := pp.wavepp.drainAndVerify(); err != nil {
			t.Fatalf("wavepp drainAndVerify: %v", err)
		}
		for _, res := range []string{"tree-pin", "stage-lease", "escrow-free", "escrow-victim", "cache-pin", "seq-alloc"} {
			if got := ledger.Outstanding(res); got != 0 {
				t.Fatalf("after drain ledger %q outstanding=%d, want 0", res, got)
			}
		}
	}

	// Compute the measured P=1 A/A divergence budgets.
	aaAloneVsBatch := comparePromptOutputs("p1-seq512", "p1-batch32", p1SeqRuns[0], p1BatchRuns[0])
	aaSeqVs128 := comparePromptOutputs("p1-seq512", "p1-seq128", p1SeqRuns[0], p1Split128Runs[0])
	aaSpreadCount := max(len(aaAloneVsBatch.diffs), len(aaSeqVs128.diffs))

	// -------------------------------------------------------------------------
	// 2. P=2 WavePP sequential shared-prefix trace (prefix reuse ON) vs P=1.
	// -------------------------------------------------------------------------
	t.Run("P2_WavePP_Sequential_Parity_and_Reuse", func(t *testing.T) {
		snap := makeSnapshot(true, 512)
		pp, ledger := newP2WavePP(t, snap, false)
		defer pp.close()

		if pp.waveppPools[0].layers != 6 || pp.waveppPools[1].layers != cfg.NumHiddenLayers-6 {
			t.Fatalf("stage pool layers = (%d, %d), want (6, %d)", pp.waveppPools[0].layers, pp.waveppPools[1].layers, cfg.NumHiddenLayers-6)
		}

		got := runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts, decodeTokens)
		hits, total, rate := pp.wavepp.counters()
		t.Logf("P=2 WavePP sequential prefix stats: hits=%d total=%d hit_rate=%.4f restored_blocks=%d stored_blocks=%d finished=%d",
			hits, total, rate, pp.wavepp.restoredBlocks.Load(), pp.wavepp.storedBlocks.Load(), pp.wavepp.finishedReqs.Load())
		if rate <= 0.75 {
			t.Fatalf("prefix hit_rate = %.4f, want > 0.75 (prefix reuse not exercised)", rate)
		}

		cmp512 := comparePromptOutputs("p1-seq512", "p2-wavepp-seq", p1SeqRuns[0], got)
		cmp128 := comparePromptOutputs("p1-seq128", "p2-wavepp-seq", p1Split128Runs[0], got)
		t.Logf("P=2 WavePP sequential vs P=1(144): %d/%d exact (diffs=%v; P=1 A/A spread=%d/%d)",
			cmp512.matched, cmp512.total, cmp512.diffs, aaSpreadCount, numPrompts)
		t.Logf("P=2 WavePP sequential vs P=1(128+16, matched suffix tile): %d/%d exact (diffs=%v)",
			cmp128.matched, cmp128.total, cmp128.diffs)
		if len(cmp128.diffs) > aaSpreadCount {
			t.Fatalf("P=2 sequential vs P=1(128+16) divergences (%d/%d: %v) exceeded P=1 A/A spread (%d/%d)",
				len(cmp128.diffs), cmp128.total, cmp128.diffs, aaSpreadCount, numPrompts)
		}
		assertCleanDrain(t, pp, ledger)
	})

	// -------------------------------------------------------------------------
	// 3. P=2 WavePP batched + chunked prefill + deterministic mid-wave
	//    cancellations vs P=1.
	// -------------------------------------------------------------------------
	t.Run("P2_WavePP_Batched_Chunked_MidWaveCancel", func(t *testing.T) {
		snap := makeSnapshot(true, 32)
		pp, ledger := newP2WavePP(t, snap, false)
		defer pp.close()

		// Deterministic anchor-driven mid-wave cancellation on the real GPU:
		// anchor decodes while a 192-token prompt prefills chunk 1 (32 rows),
		// then we cancel its context BEFORE chunk 2 so serveLoop calls endPrompt
		// mid-wave and WavePP cancels its live sequences on both stages.
		var detLoop serveLoop
		detLoop.initLoop(pp, slots)
		detLoop.maxSeqLen = maxSeqLen
		detLoop.eos = func(int32) bool { return false }
		detLoop.promptTokens = func(st *continuousbatch.State) ([]int32, error) {
			return st.PromptTokenIDs, nil
		}
		anchor := &continuousbatch.State{ID: "anchor", PromptTokenIDs: []int32{int32(cfg.BOSTokenID), 701, 702, 703}}
		aTok, err := detLoop.Prefill(ctx, anchor)
		if err != nil {
			t.Fatalf("anchor Prefill: %v", err)
		}
		anchor.Current, anchor.Generated = aTok.ID, 1

		cancelCtx, cancelPrompt := context.WithCancel(ctx)
		midPrompt := &continuousbatch.State{ID: "mid-cancel", PromptTokenIDs: makePPPromptTokens(systemPrefix, 9500, 64)}
		midResCh := make(chan continuousbatch.Result, 1)
		detLoop.StartPrefill([]continuousbatch.PrefillRequest{{Context: cancelCtx, State: midPrompt}}, func(_ int, r continuousbatch.Result) {
			midResCh <- r
		})
		// Step 1: anchor decodes + mid-cancel runs chunk 1 (31/32 prompt rows) on both stages.
		dec1 := detLoop.DecodeBatch(ctx, []*continuousbatch.State{anchor})
		if len(dec1) != 1 || dec1[0].Err != nil {
			t.Fatalf("anchor DecodeBatch(1): %+v", dec1)
		}
		anchor.Current, anchor.Generated = dec1[0].Token.ID, anchor.Generated+1
		// Now cancel mid-cancel BETWEEN chunk 1 and chunk 2!
		cancelPrompt()
		dec2 := detLoop.DecodeBatch(ctx, []*continuousbatch.State{anchor})
		if len(dec2) != 1 || dec2[0].Err != nil {
			t.Fatalf("anchor DecodeBatch(2): %+v", dec2)
		}
		midRes := <-midResCh
		if midRes.Err == nil {
			t.Fatal("mid-wave cancelled prompt succeeded, want context.Canceled error")
		}
		detLoop.Release(anchor)
		detLoop.stop()
		if got := pp.wavepp.cancelledReqs.Load(); got == 0 {
			t.Fatalf("deterministic mid-wave cancel did not trigger wavepp Cancel (cancelledReqs=%d)", got)
		}

		// Now run the 8 shared-prefix prompts batched + chunked alongside 2 additional
		// cancelled prompts through serveLoop.
		withCancels := make([][]int32, 0, len(prompts)+2)
		cancelIdx := make(map[int]bool)
		realMap := make([]int, 0, len(prompts))
		for i, p := range prompts {
			withCancels = append(withCancels, p)
			realMap = append(realMap, len(withCancels)-1)
			if i == 1 || i == 4 {
				extra := makePPPromptTokens(systemPrefix, int32(9000+i*100), 64)
				cancelIdx[len(withCancels)] = true
				withCancels = append(withCancels, extra)
			}
		}

		allGot, canceledCount := runServeLoopBatchedChunked(t, ctx, pp, slots, maxSeqLen, withCancels, decodeTokens, cancelIdx)
		got := make([][]int32, len(prompts))
		for i, idx := range realMap {
			got[i] = allGot[idx]
		}

		// Also run an explicit step-by-step partial-stage mid-wave cancellation:
		// stage 0 materialized, stage 1 still holding lease + escrow -> Cancel.
		const midReqID int64 = 777001
		midToks := makePPPromptTokens(systemPrefix, 8888, 16)
		if _, err := pp.wavepp.coord.Admit(midReqID, midToks); err != nil {
			t.Fatalf("mid-wave Admit: %v", err)
		}
		if _, err := pp.wavepp.coord.MaterializeStage(midReqID, 0); err != nil {
			t.Fatalf("mid-wave MaterializeStage(0): %v", err)
		}
		if err := pp.wavepp.coord.CheckInvariants(); err != nil {
			t.Fatalf("mid-wave CheckInvariants (stage 0 materialized, stage 1 leased+escrowed): %v", err)
		}
		if err := pp.wavepp.coord.Cancel(midReqID); err != nil {
			t.Fatalf("mid-wave Cancel: %v", err)
		}
		if err := pp.wavepp.coord.CheckInvariants(); err != nil {
			t.Fatalf("post-mid-wave-cancel CheckInvariants: %v", err)
		}

		hits, total, rate := pp.wavepp.counters()
		t.Logf("P=2 WavePP batched+chunked+cancel: hits=%d/%d (%.4f), loop_canceled=%d, wavepp_canceled=%d, finished=%d",
			hits, total, rate, canceledCount+1, pp.wavepp.cancelledReqs.Load(), pp.wavepp.finishedReqs.Load())

		cmpBatch := comparePromptOutputs("p1-batch32", "p2-wavepp-batch", p1BatchRuns[0], got)
		cmpSeq := comparePromptOutputs("p1-seq512", "p2-wavepp-batch", p1SeqRuns[0], got)
		t.Logf("P=2 WavePP batched vs P=1 batched(32): %d/%d exact (diffs=%v)", cmpBatch.matched, cmpBatch.total, cmpBatch.diffs)
		t.Logf("P=2 WavePP batched vs P=1 sequential(512): %d/%d exact (diffs=%v; P=1 A/A spread=%d/%d)",
			cmpSeq.matched, cmpSeq.total, cmpSeq.diffs, aaSpreadCount, numPrompts)

		maxAllowed := max(aaSpreadCount, len(comparePromptOutputs("p1-batch-0", "p1-batch-1", p1BatchRuns[0], p1BatchRuns[1]).diffs))
		if len(cmpBatch.diffs) > maxAllowed {
			t.Fatalf("P=2 batched divergences (%d/%d: %v) exceeded P=1 A/A spread (%d/%d)",
				len(cmpBatch.diffs), cmpBatch.total, cmpBatch.diffs, maxAllowed, numPrompts)
		}
		assertCleanDrain(t, pp, ledger)
	})

	// -------------------------------------------------------------------------
	// 4. Cross-stage eviction divergence + live monotone reconciliation on GB10.
	//    Runs two controls:
	//    (a) matched_96_48: warm prompt 0 with prompt_rows_per_step=96 so the
	//        cached 96-token prefix uses the exact same 96-row GEMM plan as
	//        P=1(96+48); after EvictStage(1, 3), reconciled prompt 1 (96+48)
	//        must match P=1(96+48) 32/32 tokens identically.
	//    (b) cross_plan_144_to_96_48: warm prompt 0 with 144-row prefill, evict
	//        3 blocks on stage 1, and report any BF16 cross-plan token diff
	//        against P=1(144) and P=1(96+48) with its first-divergence position.
	// -------------------------------------------------------------------------
	t.Run("P2_WavePP_CrossStageEviction_Reconcile_Live", func(t *testing.T) {
		// Reference P=1 unsplit capped at 96 prompt rows/step (actual 96+48 split).
		p1Split96Snap := makeSnapshot(false, 96)
		p1Split96Step, err := newServeStepWithSettings(dev, nil, w, cfg, slots, p1Split96Snap)
		if err != nil {
			t.Fatalf("newServeStep(P=1 96+48): %v", err)
		}
		defer p1Split96Step.close()
		p1Split96Dev := ppTestRowCapDevice{stepDevice: &ppTestUnsplitDevice{step: p1Split96Step, snapshot: p1Split96Snap}, maxPromptRows: 96}
		p1Split96 := runServeLoopGreedy(t, p1Split96Dev, slots, maxSeqLen, prompts[1:2], decodeTokens)

		t.Run("matched_96_48_exact", func(t *testing.T) {
			snap := makeSnapshot(true, 96)
			pp, ledger := newP2WavePP(t, snap, false)
			defer pp.close()

			ppCap := ppTestRowCapDevice{stepDevice: pp, maxPromptRows: 96}
			_ = runServeLoopGreedy(t, ppCap, slots, maxSeqLen, prompts[:1], decodeTokens)
			ev, err := pp.wavepp.coord.EvictStage(1, 3)
			if err != nil || ev != 3 {
				t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
			}
			got := runServeLoopGreedy(t, ppCap, slots, maxSeqLen, prompts[1:2], decodeTokens)
			stats := pp.wavepp.coord.Stats()
			t.Logf("matched_96_48 reconciliation stats: rounds=%d trims=%d stage_evictions=%d",
				stats.ReconcileRounds, stats.ReconcileTrims, stats.StageEvictions)
			if stats.ReconcileTrims == 0 {
				t.Fatal("expected ReconcileTrims > 0 after stage-1-only eviction")
			}
			if pos := firstTokenDivergence(p1Split96[0], got[0]); pos >= 0 {
				t.Fatalf("matched_96_48 reconciled prompt 1 diverged from P=1(96+48) at pos %d (p1_96_48=%d p2_96_48=%d)",
					pos, p1Split96[0][pos], got[0][pos])
			}
			t.Logf("PASS matched_96_48 reconciled prompt 1 vs P=1(96+48): 32/32 greedy tokens identical")
			assertCleanDrain(t, pp, ledger)
		})

		t.Run("cross_plan_144_to_96_48", func(t *testing.T) {
			snap := makeSnapshot(true, 512)
			pp, ledger := newP2WavePP(t, snap, false)
			defer pp.close()

			_ = runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts[:1], decodeTokens)
			ev, err := pp.wavepp.coord.EvictStage(1, 3)
			if err != nil || ev != 3 {
				t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
			}
			got := runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts[1:2], decodeTokens)
			stats := pp.wavepp.coord.Stats()
			t.Logf("cross_plan reconciliation stats: rounds=%d trims=%d stage_evictions=%d",
				stats.ReconcileRounds, stats.ReconcileTrims, stats.StageEvictions)
			if stats.ReconcileTrims == 0 {
				t.Fatal("expected ReconcileTrims > 0 after stage-1-only eviction")
			}
			if pos144 := firstTokenDivergence(p1SeqRuns[0][1], got[0]); pos144 >= 0 {
				t.Logf("cross_plan(144->96+48) vs P=1(144): firstDivPos=%d (p1_144=%d p2=%d; BF16 cross-plan spread, P=1 A/A=%d/%d)",
					pos144, p1SeqRuns[0][1][pos144], got[0][pos144], aaSpreadCount, numPrompts)
			} else {
				t.Logf("cross_plan(144->96+48) vs P=1(144): 32/32 exact")
			}
			if pos96 := firstTokenDivergence(p1Split96[0], got[0]); pos96 >= 0 {
				t.Logf("cross_plan(144->96+48) vs P=1(96+48): firstDivPos=%d (p1_96_48=%d p2=%d)",
					pos96, p1Split96[0][pos96], got[0][pos96])
			} else {
				t.Logf("cross_plan(144->96+48) vs P=1(96+48): 32/32 exact")
			}
			assertCleanDrain(t, pp, ledger)
		})
	})

	// -------------------------------------------------------------------------
	// 5. Negative control: corrupting a cached block in stage 1's GPU KV pool
	//    must visibly change the restored prompt's greedy tokens.
	// -------------------------------------------------------------------------
	t.Run("P2_WavePP_NegativeControl_Stage1PoolCorrupt", func(t *testing.T) {
		snap := makeSnapshot(true, 512)
		pp, ledger := newP2WavePP(t, snap, false)
		defer pp.close()

		_ = runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts[:1], decodeTokens)
		poolBlk, ok := pp.wavepp.firstCachedPoolBlock(1, prompts[1])
		if !ok {
			t.Fatal("expected cached block on stage 1 for prompt 1")
		}
		if err := pp.waveppPools[1].corruptPoolBlock(pp.stages[1], poolBlk); err != nil {
			t.Fatalf("corruptPoolBlock(stage 1, blk %d): %v", poolBlk, err)
		}
		got := runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts[1:2], decodeTokens)
		pos := firstTokenDivergence(p1SeqRuns[0][1], got[0])
		if pos < 0 {
			t.Fatalf("NEGATIVE CONTROL FAILED: corrupting stage 1 GPU pool block %d did not change prompt 1 output!", poolBlk)
		}
		t.Logf("NEGATIVE CONTROL KILLED: corrupting stage 1 GPU pool block %d diverged at token pos %d (want %d got %d)",
			poolBlk, pos, p1SeqRuns[0][1][pos], got[0][pos])
		assertCleanDrain(t, pp, ledger)
	})

	// -------------------------------------------------------------------------
	// 6. Condition (1) live on GB10: multi-block RadixTree granularity parity.
	// -------------------------------------------------------------------------
	t.Run("P2_WavePP_MultiBlockRadix_Parity", func(t *testing.T) {
		snap := makeSnapshot(true, 512)
		pp, ledger := newP2WavePP(t, snap, true)
		defer pp.close()

		got := runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts[:4], decodeTokens)
		cmp := comparePromptOutputs("p1-seq", "p2-wavepp-multiblock", p1SeqRuns[0][:4], got)
		t.Logf("P=2 WavePP multi-block RadixTree (Tree().Len()=%d) vs P=1: %d/%d exact (diffs=%v)",
			pp.wavepp.coord.Tree().Len(), cmp.matched, cmp.total, cmp.diffs)
		if len(cmp.diffs) > aaSpreadCount {
			t.Fatalf("multi-block P=2 divergences (%d/%d: %v) exceeded P=1 A/A spread (%d/%d)",
				len(cmp.diffs), cmp.total, cmp.diffs, aaSpreadCount, numPrompts)
		}
		assertCleanDrain(t, pp, ledger)
	})
}
