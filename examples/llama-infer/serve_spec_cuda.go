//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"path/filepath"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// trySpeculateBatch runs under stepMu. For C=1 it delegates to trySpeculate
// so single-slot latency and n-gram speculation are unchanged. For C=2..8
// greedy batches with a multi-slot draft model and no pending prefills, it
// drafts K steps in batch and verifies all B*(K+1) rows on the target model.
func (b *serveBackend) trySpeculateBatch(ctx context.Context, decodeStates []*continuousbatch.State, results []continuousbatch.Result, owners []int, enter time.Time, gap time.Duration) bool {
	if len(decodeStates) == 1 {
		return b.trySpeculate(ctx, decodeStates[0], &results[owners[0]], enter, gap)
	}
	bd, ok := b.drafter.(serveBatchDrafter)
	if !ok || bd == nil || len(decodeStates) > serveBatchedSpecMaxSlots || len(decodeStates) > bd.MaxSlots() {
		return false
	}
	b.mu.Lock()
	pending := len(b.pending)
	b.mu.Unlock()
	if pending != 0 {
		return false
	}

	seqs := make([]serveSequence, len(decodeStates))
	reqs := make([]draftBatchReq, len(decodeStates))
	for i, state := range decodeStates {
		if state.Sampler != nil {
			sampler, ok := state.Sampler.(SamplerConfig)
			if !ok || !sampler.Greedy() {
				return false
			}
		}
		if _, traced := state.Trace.(*requestTrace); traced {
			return false
		}
		seq, ok := state.KV.(serveSequence)
		if !ok {
			return false
		}
		seqs[i] = seq
		maxK := min(serveVerifyRows-1, b.step.maxRows-1, b.step.cfg.MaxSeqLen-state.Position-1, state.Limit-state.Generated-1)
		reqs[i] = draftBatchReq{
			slot:    seq.slot,
			gen:     seq.gen,
			current: state.Current,
			pos:     state.Position,
			maxK:    maxK,
		}
	}

	snapshot := b.stepSnapshot(ctx)
	if snapshot == nil {
		snapshot = b.step.runtimeSnapshot
	}

	drafts := bd.DraftBatch(reqs)
	if len(drafts) != len(decodeStates) {
		return false
	}
	totalDrafted := 0
	for _, d := range drafts {
		totalDrafted += len(d)
	}
	if totalDrafted == 0 {
		return false
	}

	// Build verify rows grouped contiguously by slot.
	totalRows := len(decodeStates) + totalDrafted
	rows := make([]serveRow, 0, totalRows)
	states := make([]*continuousbatch.State, 0, totalRows)
	offsets := make([]int, len(decodeStates))
	counts := make([]int, len(decodeStates))
	for i, state := range decodeStates {
		offsets[i] = len(rows)
		d := drafts[i]
		n := len(d) + 1
		counts[i] = n
		for j := range n {
			tok := state.Current
			if j > 0 {
				tok = d[j-1]
			}
			rows = append(rows, serveRow{token: tok, slot: seqs[i].slot, pos: state.Position + j, seq: seqs[i].gen})
			states = append(states, state)
		}
	}

	target := make([]int32, totalRows)
	var (
		rec *serveStepRecord
		err error
	)
	if b.step.fp8 && fp8SpecExactModeFromEnv() == fp8SpecExactSerial {
		// Guaranteed bit-exact FP8 verification: run each slot's rows at M=1
		// with early stop on first mismatch.
		b.speculating = true
		for i := range decodeStates {
			off := offsets[i]
			n := counts[i]
			d := drafts[i]
			for j := range n {
				var out []int32
				out, rec, err = b.runRowsLocked(ctx, rows[off+j:off+j+1], states[off+j:off+j+1], enter, gap, false)
				if err != nil {
					break
				}
				target[off+j] = out[0]
				if j < len(d) && target[off+j] != d[j] {
					break
				}
			}
			if err != nil {
				break
			}
		}
		b.speculating = false
	} else {
		// Partition slots into verify chunks of at most serveBatchVerifyRows
		// (64), keeping each slot's consecutive rows together in one step.
		// For C<=8 and K<=7 (<=64 rows), this executes as one single CUDA graph.
		chunks := planBatchVerifyChunks(counts, min(serveBatchVerifyRows, b.step.maxRows))
		b.step.verifying, b.speculating = true, true
		for cIdx, ch := range chunks {
			rowStart := offsets[ch.slotStart]
			lastSlot := ch.slotEnd - 1
			rowEnd := offsets[lastSlot] + counts[lastSlot]
			chunkEnter, chunkGap := enter, gap
			if cIdx > 0 {
				chunkEnter, chunkGap = time.Time{}, 0
			}
			var out []int32
			out, rec, err = b.runRowsLocked(ctx, rows[rowStart:rowEnd], states[rowStart:rowEnd], chunkEnter, chunkGap, false)
			if err != nil {
				break
			}
			copy(target[rowStart:rowEnd], out)
		}
		b.step.verifying, b.speculating = false, false
	}
	if err != nil {
		for _, owner := range owners {
			results[owner].Err = fmt.Errorf("cuda batched spec verify: %w", err)
		}
		return true
	}

	var batchStats serveSpecStats
	decodeReqIDs := make([]string, 0, len(decodeStates))
	for i, state := range decodeStates {
		owner := owners[i]
		slotTarget := target[offsets[i] : offsets[i]+counts[i]]
		slotDraft := drafts[i]
		ids, slotStats, done, ferr := finishServeDraft(seqs[i].spec, slotTarget, slotDraft, state.Generated, state.MinTokens, b.cfg.IsEOS)
		if ferr != nil {
			results[owner].Err = ferr
			continue
		}
		if len(slotDraft) > 0 {
			bd.Verified(seqs[i].slot, seqs[i].gen, slotStats.AcceptedTokens)
		}
		batchStats.DraftedTokens += slotStats.DraftedTokens
		batchStats.AcceptedTokens += slotStats.AcceptedTokens
		batchStats.TokensPerStep += slotStats.TokensPerStep

		results[owner].Done = done
		for j, id := range ids {
			tok := continuousbatch.Token{ID: id, StepID: b.stepIDs.Load(), AdmissionStepID: seqs[i].admissionStepID, SettingsGeneration: snapshot.Generation}
			if b.syncDetok {
				text, derr := b.Detokenize(id)
				if derr != nil {
					results[owner].Err = derr
					break
				}
				tok.Text = text
			}
			results[owner].Tokens = append(results[owner].Tokens, tok)
			if rec != nil {
				rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{ReqID: state.ID, TokenIdx: state.Generated + j, TokenID: id, AdmissionStepID: seqs[i].admissionStepID})
			}
		}
		decodeReqIDs = append(decodeReqIDs, state.ID)
	}
	if batchStats.DraftedTokens > 0 {
		batchStats.AcceptanceRate = float64(batchStats.AcceptedTokens) / float64(batchStats.DraftedTokens)
	}
	if rec != nil {
		rec.DecodeReqIDs = decodeReqIDs
		rec.Speculation = &batchStats
		b.step.stepLog.finishStep(rec)
	}
	if b.step.hostTiming || b.step.stepLog != nil {
		b.lastStepEnd = time.Now()
	}
	return true
}

// trySpeculate runs under stepMu. It handles one request only, so prefills
// and wider batches retain their normal scheduling and tracing paths.
func (b *serveBackend) trySpeculate(ctx context.Context, state *continuousbatch.State, result *continuousbatch.Result, enter time.Time, gap time.Duration) bool {
	// Verification accepts a greedy draft prefix. Sampled requests must
	// use ordinary decoding so each token gets its own sampling step.
	if state.Sampler != nil {
		sampler, ok := state.Sampler.(SamplerConfig)
		if !ok || !sampler.Greedy() {
			return false
		}
	}
	// A phase-only trace does not trace steps, so it does not stop
	// speculation; a request trace does.
	_, traced := state.Trace.(*requestTrace)
	seq, ok := state.KV.(serveSequence)
	ngram := seq.spec != nil && b.step.runtimeSnapshot.Model.SpecNgram != 0
	if !ok || (!ngram && b.drafter == nil) || traced {
		return false
	}
	snapshot := b.stepSnapshot(ctx)
	if snapshot == nil {
		snapshot = b.step.runtimeSnapshot
	}
	b.mu.Lock()
	pending, live := len(b.pending), b.live
	b.mu.Unlock()
	if pending != 0 || live != 1 {
		return false
	}
	var draft []int32
	if b.drafter != nil {
		k := min(serveVerifyRows-1, b.step.maxRows-1, b.step.cfg.MaxSeqLen-state.Position-1, state.Limit-state.Generated-1)
		if k > 0 {
			draft = b.drafter.Draft(seq.slot, seq.gen, state.Current, state.Position, k)
		}
	} else {
		draft = seq.spec.draft(snapshot.Model.SpecNgram, state.Position, b.step.cfg.MaxSeqLen, state.Limit-state.Generated)
	}
	if len(draft) == 0 {
		return false
	}
	rows := make([]serveRow, len(draft)+1)
	states := make([]*continuousbatch.State, len(rows))
	for i := range rows {
		token := state.Current
		if i > 0 {
			token = draft[i-1]
		}
		rows[i] = serveRow{token: token, slot: seq.slot, pos: state.Position + i, seq: seq.gen}
		states[i] = state
	}
	// RoPEStore writes distinct (slot, position) cells. The next kernel in
	// the same stream sees all writes; attention row j reads only <= pos+j.
	// Use singleton attention, matching the normal decode kernel rather
	// than changing to the tiled-prefill reduction for this short sequence.
	var (
		target []int32
		rec    *serveStepRecord
		err    error
	)
	if b.step.fp8 && fp8SpecExactModeFromEnv() == fp8SpecExactSerial {
		// Guaranteed bit-exact FP8 verification: run each row at M=1 with early
		// stop on first draft mismatch so every token executes the exact M=1
		// cuBLASLt graph.
		target = make([]int32, len(rows))
		b.speculating = true
		for i := range rows {
			var out []int32
			out, rec, err = b.runRowsLocked(ctx, rows[i:i+1], states[i:i+1], enter, gap, false)
			if err != nil {
				break
			}
			target[i] = out[0]
			if i < len(draft) && target[i] != draft[i] {
				break
			}
		}
		b.speculating = false
	} else {
		b.step.verifying, b.speculating = true, true
		target, rec, err = b.runRowsLocked(ctx, rows, states, enter, gap, false)
		b.step.verifying, b.speculating = false, false
	}
	if err != nil {
		result.Err = fmt.Errorf("cuda spec verify: %w", err)
		return true
	}
	ids, stats, done, err := finishServeDraft(seq.spec, target, draft, state.Generated, state.MinTokens, b.cfg.IsEOS)
	if err != nil {
		result.Err = err
		return true
	}
	if b.drafter != nil {
		b.drafter.Verified(seq.slot, seq.gen, stats.AcceptedTokens)
	}
	result.Done = done
	for i, id := range ids {
		tok := continuousbatch.Token{ID: id, StepID: b.stepIDs.Load(), AdmissionStepID: seq.admissionStepID, SettingsGeneration: snapshot.Generation}
		if b.syncDetok {
			text, err := b.Detokenize(id)
			if err != nil {
				result.Err = err
				return true
			}
			tok.Text = text
		}
		result.Tokens = append(result.Tokens, tok)
		if rec != nil {
			rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{ReqID: state.ID, TokenIdx: state.Generated + i, TokenID: id, AdmissionStepID: seq.admissionStepID})
		}
	}
	if rec != nil {
		rec.DecodeReqIDs = []string{state.ID}
		rec.Speculation = &stats
		b.step.stepLog.finishStep(rec)
	}
	if b.step.hostTiming || b.step.stepLog != nil {
		b.lastStepEnd = time.Now()
	}
	return true
}

// setDrafter installs d to draft speculative steps for greedy requests in
// place of the n-gram history, wrapping b.dev so d observes every target step.
// A nil d restores n-gram drafting.
func (b *serveBackend) setDrafter(d serveDrafter) {
	if w, ok := b.dev.(serveDrafterDevice); ok {
		b.dev = w.stepDevice
	}
	b.drafter = d
	if d != nil {
		b.dev = serveDrafterDevice{stepDevice: b.dev, drafter: d, speculating: &b.speculating}
		configureFP8SpecExact(b.step)
	}
}

// cudaDraftStepper runs a draft model's single- or multi-slot serveStep on CUDA.
type cudaDraftStepper struct {
	step *serveStep
}

func (s *cudaDraftStepper) Step(ctx context.Context, tokens []int32, startPos int) (int32, error) {
	n := len(tokens)
	if n == 0 {
		return 0, fmt.Errorf("draft step: empty tokens")
	}
	if n == 1 {
		next, err := s.step.run(ctx, []serveRow{{token: tokens[0], slot: 0, pos: startPos}}, []int{0})
		if err != nil {
			return 0, err
		}
		return next[0], nil
	}
	// Short catch-up (e.g. 2 tokens after full acceptance a == K): run with
	// verifying=true so the draft model stays on its fused megakernel + CUDA
	// graph instead of switching to the tiled-prefill path.
	if n <= serveVerifyRows {
		rows := make([]serveRow, n)
		outputs := make([]int, n)
		for i, tok := range tokens {
			rows[i] = serveRow{token: tok, slot: 0, pos: startPos + i}
			outputs[i] = i
		}
		s.step.verifying = true
		next, err := s.step.run(ctx, rows, outputs)
		s.step.verifying = false
		if err != nil {
			return 0, err
		}
		return next[n-1], nil
	}
	// Prompt prefill catch-up: chunk by the draft step's prefill row limit.
	chunkLimit := s.step.prefillRows
	if chunkLimit <= 0 || chunkLimit > s.step.maxRows {
		chunkLimit = s.step.maxRows
	}
	var lastTok int32
	for off := 0; off < n; {
		end := min(off+chunkLimit, n)
		chunk := tokens[off:end]
		rows := make([]serveRow, len(chunk))
		for i, tok := range chunk {
			rows[i] = serveRow{token: tok, slot: 0, pos: startPos + off + i}
		}
		var outputs []int
		if end == n {
			outputs = []int{len(chunk) - 1}
		}
		next, err := s.step.run(ctx, rows, outputs)
		if err != nil {
			return 0, err
		}
		if end == n {
			lastTok = next[0]
		}
		off = end
	}
	return lastTok, nil
}

// StepBatch runs a batch of draft rows across one or more draft KV slots.
func (s *cudaDraftStepper) StepBatch(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error) {
	n := len(rows)
	if n == 0 {
		return nil, nil
	}
	// Prefill-only catch-up (no outputs requested): chunk by prefillRows.
	if len(outputs) == 0 {
		chunkLimit := s.step.prefillRows
		if chunkLimit <= 0 || chunkLimit > s.step.maxRows {
			chunkLimit = s.step.maxRows
		}
		for off := 0; off < n; {
			end := min(off+chunkLimit, n)
			if _, err := s.step.run(ctx, rows[off:end], nil); err != nil {
				return nil, err
			}
			off = end
		}
		return nil, nil
	}
	// Check whether any slot has consecutive rows in this batch.
	hasConsecutive := false
	for i := 1; i < n; i++ {
		if rows[i].slot == rows[i-1].slot {
			hasConsecutive = true
			break
		}
	}
	// Fast path: 1 row per slot (M=B decode step, hits M8 megakernel / graph).
	if !hasConsecutive && n <= serveBatchVerifyRows {
		return s.step.run(ctx, rows, outputs)
	}
	// Short multi-row catch-up (e.g. 1-2 rows per slot after full acceptance):
	// run with verifying=true and full outputs so it hits pre-warmed graphs.
	if n <= serveBatchVerifyRows {
		allOutputs := make([]int, n)
		for i := range n {
			allOutputs[i] = i
		}
		s.step.verifying = true
		allNext, err := s.step.run(ctx, rows, allOutputs)
		s.step.verifying = false
		if err != nil {
			return nil, err
		}
		res := make([]int32, len(outputs))
		for i, idx := range outputs {
			res[i] = allNext[idx]
		}
		return res, nil
	}
	// Long single-slot prefill catch-up with trailing output.
	chunkLimit := s.step.prefillRows
	if chunkLimit <= 0 || chunkLimit > s.step.maxRows {
		chunkLimit = s.step.maxRows
	}
	var lastTok int32
	for off := 0; off < n; {
		end := min(off+chunkLimit, n)
		var chunkOuts []int
		if end == n {
			chunkOuts = []int{end - off - 1}
		}
		next, err := s.step.run(ctx, rows[off:end], chunkOuts)
		if err != nil {
			return nil, err
		}
		if end == n && len(next) > 0 {
			lastTok = next[0]
		}
		off = end
	}
	return []int32{lastTok}, nil
}

// serveDraftModel couples a CUDA draft serveStep with a draftModelDrafter.
type serveDraftModel struct {
	*draftModelDrafter
	step *serveStep
}

func (m *serveDraftModel) Close() error {
	if m == nil || m.step == nil {
		return nil
	}
	err := m.step.close()
	m.step = nil
	return err
}

func newServeDraftModel(targetEngine *ModelEngine, draftPath string, draftK, targetSlots int) (*serveDraftModel, error) {
	if draftK <= 0 {
		draftK = 4
	}
	if draftK >= serveVerifyRows {
		return nil, fmt.Errorf("spec draft: k=%d exceeds max %d", draftK, serveVerifyRows-1)
	}
	draftSlots := min(max(1, targetSlots), serveBatchedSpecMaxSlots)
	loaded, err := LoadModelConfig(draftPath)
	if err != nil {
		return nil, fmt.Errorf("spec draft: load config %q: %w", draftPath, err)
	}
	if loaded.VocabSize != targetEngine.mCfg.VocabSize {
		return nil, fmt.Errorf("spec draft: vocab mismatch (draft=%d target=%d)", loaded.VocabSize, targetEngine.mCfg.VocabSize)
	}
	maxSeq := targetEngine.mCfg.MaxSeqLen
	if loaded.MaxSeqLen > 0 && loaded.MaxSeqLen < maxSeq {
		maxSeq = loaded.MaxSeqLen
	}
	draftPrecision := normalizeSpecPrecision("", targetEngine != nil && targetEngine.weights != nil && targetEngine.weights.fp8)
	draftCfg := Config{
		Name:        filepath.Base(draftPath),
		ModelPath:   draftPath,
		VocabSize:   loaded.VocabSize,
		Dim:         loaded.HiddenSize,
		HiddenDim:   loaded.IntermediateSize,
		NumLayers:   loaded.NumHiddenLayers,
		NumHeads:    loaded.NumAttentionHeads,
		NumKVHeads:  loaded.NumKeyValueHeads,
		HeadDim:     loaded.HeadDim(),
		MaxSeqLen:   maxSeq,
		Eps:         loaded.RmsNormEps,
		RopeTheta:   loaded.RopeTheta,
		Precision:   draftPrecision,
		BOSTokenID:  loaded.BOSTokenID,
		EOSTokenID:  loaded.EOSTokenID,
		EOSTokenIDs: loaded.EOSTokenIDs,
	}
	draftEng, err := GetOrCompileCudaEngine(draftCfg)
	if err != nil {
		return nil, fmt.Errorf("spec draft: load engine: %w", err)
	}
	draftMgr, err := servesettings.New(servesettings.Options{
		Bootstrap: specDraftSettingsBootstrap(draftPrecision, draftSlots),
	})
	if err != nil {
		return nil, fmt.Errorf("spec draft: settings: %w", err)
	}
	draftStep, err := newServeStepWithSettings(draftEng.dev, draftEng.memory, draftEng.weights, draftEng.mCfg, draftSlots, draftMgr.Snapshot())
	if err != nil {
		return nil, fmt.Errorf("spec draft: serve step: %w", err)
	}
	// Pre-warm draft CUDA graphs covering M=1..min(max(2, draftSlots*2), serveVerifyRows).
	// For draftSlots=8 this warms 1, 2, 4, 8 (M8 megakernel), and 16 (2x catch-up).
	if !draftStep.eager {
		warmMax := min(max(2, draftSlots*2), serveVerifyRows)
		if err := draftEng.dev.WithContext(func() error {
			for _, m := range mega.PadWidths(warmMax) {
				if _, err := draftStep.graph(serveShape{rows: m, outputs: m, singles: m}); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			_ = draftStep.close()
			return nil, fmt.Errorf("spec draft: warm graphs: %w", err)
		}
	}
	stepper := &cudaDraftStepper{step: draftStep}
	return &serveDraftModel{
		draftModelDrafter: newBatchDraftModelDrafter(stepper, stepper, draftK, draftSlots),
		step:              draftStep,
	}, nil
}

// runSpecCLICuda runs one-shot CLI generation with speculative decoding on the
// CUDA serving backend and prints throughput and acceptance metrics.
func runSpecCLICuda(ctx context.Context, eng *ModelEngine, cfg Config) error {
	if eng.weights == nil || eng.weights.DType() != WeightBF16 {
		return fmt.Errorf("spec-draft-path requires bf16 or fp8 weights (got %s); pass -precision bf16 or -precision fp8", eng.weights.DType())
	}
	precision := normalizeSpecPrecision(cfg.Precision, eng.weights.fp8)
	prompt := cfg.Prompt
	if prompt == "" {
		prompt = "The capital of France is"
	}
	maxTokens := cfg.GenTokens
	if maxTokens <= 0 {
		maxTokens = 10
	}
	mgr, err := servesettings.New(servesettings.Options{
		Bootstrap: specSettingsBootstrap(precision),
	})
	if err != nil {
		return fmt.Errorf("spec cli settings: %w", err)
	}
	serverCfg := cfg
	serverCfg.Settings = mgr
	backend, err := newServeBackend(eng, serverCfg, 1)
	if err != nil {
		return fmt.Errorf("spec cli backend: %w", err)
	}
	defer backend.Close()
	if err := backend.setSettings(mgr); err != nil {
		return fmt.Errorf("spec cli apply settings: %w", err)
	}
	sched, err := continuousbatch.New(backend, continuousbatch.Config{
		MaxActive:      1,
		MaxQueue:       4,
		MaxBatch:       1,
		TokenBuffer:    256,
		PrefillWorkers: 1,
	})
	if err != nil {
		return fmt.Errorf("spec cli scheduler: %w", err)
	}
	defer sched.Close()

	fmt.Printf("--- Speculative Decoding (NVIDIA CUDA, precision=%s, draft=%s, K=%d) ---\n", precision, filepath.Base(cfg.SpecDraftPath), cfg.SpecDraftK)
	fmt.Printf("Prompt: %q\n", prompt)
	tStart := time.Now()
	stream, err := sched.Submit(ctx, continuousbatch.Request{
		ID:        "cli-spec",
		Prompt:    prompt,
		MaxTokens: maxTokens,
		Sampler:   SamplerConfig{Temperature: 0},
	})
	if err != nil {
		return err
	}
	var firstAt time.Time
	generated := 0
	for tok := range stream.Tokens {
		if generated == 0 {
			firstAt = time.Now()
		}
		fmt.Print(tok.Text)
		generated++
	}
	if err := <-stream.Done; err != nil {
		return err
	}
	endAt := time.Now()
	prefillDur := firstAt.Sub(tStart)
	decDur := endAt.Sub(firstAt)
	fmt.Printf("\n\n--- CUDA Speculative Performance Metrics ---\n")
	fmt.Printf("Prefill Time : %v\n", prefillDur)
	fmt.Printf("Decode Time  : %v (%d generated tokens)\n", decDur, generated)
	if generated > 1 && decDur.Seconds() > 0 {
		fmt.Printf("Throughput   : %.2f tokens/sec\n", float64(generated-1)/decDur.Seconds())
	}
	if dm, ok := backend.drafter.(*serveDraftModel); ok {
		st := dm.Stats()
		fmt.Printf("Speculation  : steps=%d drafted=%d accepted=%d acceptance=%.1f%% tokens/step=%.2f\n",
			st.Steps, st.Drafted, st.Accepted, 100*st.AcceptanceRate(), st.TokensPerStep())
	}
	return nil
}
