//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"testing"
	"time"

	"github.com/tmc/fuzztape/budget"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// ppBenchP1Device adapts a single unsplit *serveStep (with optional real
// servePrefixGPU pool cache) to stepDevice for the single-GPU P=1 context arm.
type ppBenchP1Device struct {
	mu       sync.Mutex
	step     *serveStep
	snapshot *servesettings.Snapshot
	prefixOn bool
}

var _ stepDevice = (*ppBenchP1Device)(nil)

func (d *ppBenchP1Device) begin(context.Context, int) *servesettings.Snapshot { return d.snapshot }
func (d *ppBenchP1Device) label(stepLabel)                                    {}
func (d *ppBenchP1Device) promptRows(limit int) int                           { return limit }
func (d *ppBenchP1Device) prefixCache() bool                                  { return d.prefixOn && d.step.prefixGPU != nil }
func (d *ppBenchP1Device) timed() bool                                        { return false }
func (d *ppBenchP1Device) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (d *ppBenchP1Device) noteHost(int, time.Duration, time.Duration, time.Duration) {}
func (d *ppBenchP1Device) logStep(*serveStepRecord)                                  {}
func (d *ppBenchP1Device) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

func (d *ppBenchP1Device) preparePromptLocked(p *servePrompt, enabled bool) {
	p.prefixChecked = true
	p.slotMatched = 0
	if !enabled || !d.prefixOn || d.step.prefixGPU == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	cachedTokens, usePool, match := d.step.prefixGPU.state.observePromptWithSlot(p.tokens, 0, true)
	if cachedTokens <= 0 || !usePool {
		return
	}
	pairs := make([]int32, 0, 2*len(match.Blocks))
	for seqBlk, poolBlk := range match.Blocks {
		pairs = append(pairs, int32(seqBlk), int32(poolBlk))
	}
	d.step.prefixGPU.pendingRestores = append(d.step.prefixGPU.pendingRestores, servePrefixBlockTransfer{
		slot:  p.seq.slot,
		pairs: pairs,
	})
	p.next = match.SuffixStart
}

func (d *ppBenchP1Device) queuePrefixStores(p *servePrompt, enabled bool) {
	if !enabled || !d.prefixOn || d.step.prefixGPU == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	writes := d.step.prefixGPU.state.storeBlocks(p.tokens, p.next)
	if len(writes) == 0 {
		return
	}
	pairs := make([]int32, 0, 2*len(writes))
	for _, w := range writes {
		pairs = append(pairs, int32(w.BlockIndex), int32(w.PoolSlot))
	}
	d.step.prefixGPU.pendingStores = append(d.step.prefixGPU.pendingStores, servePrefixBlockTransfer{
		slot:  p.seq.slot,
		pairs: pairs,
	})
}

func (d *ppBenchP1Device) endPrompt(*servePrompt) {}

func (d *ppBenchP1Device) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error) {
	if sample != nil {
		return d.step.runSampled(ctx, rows, outputs, sample, plan)
	}
	return d.step.run(ctx, rows, outputs)
}

func (d *ppBenchP1Device) resetPrefixCache() {
	if d.step == nil || d.step.prefixGPU == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	pg := d.step.prefixGPU
	bytesPerBlock := int64(2) * int64(pg.layers) * int64(servePrefixBlockTokens) * int64(pg.kvDim) * 2
	pg.state = newServePrefixCacheState(pg.poolBlocks, bytesPerBlock)
	pg.pendingRestores = pg.pendingRestores[:0]
	pg.pendingStores = pg.pendingStores[:0]
}

func (d *ppBenchP1Device) counters() (uint64, uint64) {
	if d.step == nil || d.step.prefixGPU == nil {
		return 0, 0
	}
	h, tot, _ := d.step.prefixGPU.state.counters()
	return h, tot
}

// runPPBenchWorkload replays bySession through dev via serveLoop +
// continuousbatch at concurrency (1 = sequential sessions, >1 = concurrent
// multi-turn sessions), recording per-request TTFT, E2E, TPOT, MaxITL, and
// exact output token hashes.
func runPPBenchWorkload(t *testing.T, ctx context.Context, dev stepDevice, slots, maxSeqLen int, bySession [][]ppBenchRequest, concurrency, decodeTokens int, counterFn func() (uint64, uint64)) ppBenchRoundMetrics {
	t.Helper()
	var loop serveLoop
	loop.initLoop(dev, slots)
	loop.maxSeqLen = maxSeqLen
	loop.eos = func(int32) bool { return false }
	loop.promptTokens = func(st *continuousbatch.State) ([]int32, error) {
		return st.PromptTokenIDs, nil
	}
	totalReqs := 0
	for _, s := range bySession {
		totalReqs += len(s)
	}
	sched, err := continuousbatch.New(&loop, continuousbatch.Config{
		MaxActive:   slots,
		MaxQueue:    totalReqs + slots,
		TokenBuffer: decodeTokens + 1,
	})
	if err != nil {
		t.Fatalf("continuousbatch.New: %v", err)
	}
	defer func() {
		sched.Close()
		loop.stop()
	}()

	var hitsBefore, totBefore uint64
	if counterFn != nil {
		hitsBefore, totBefore = counterFn()
	}

	obsCh := make(chan ppBenchObservation, totalReqs)
	errCh := make(chan error, totalReqs)
	sem := make(chan struct{}, max(1, concurrency))
	var wg sync.WaitGroup

	wallStart := time.Now()
	for _, sessionReqs := range bySession {
		wg.Add(1)
		go func(reqs []ppBenchRequest) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			for _, req := range reqs {
				submitAt := time.Now()
				resp, err := sched.Submit(ctx, continuousbatch.Request{
					ID:             req.Key,
					PromptTokenIDs: req.Prompt,
					MaxTokens:      decodeTokens,
					MinTokens:      decodeTokens,
				})
				if err != nil {
					errCh <- fmt.Errorf("%s Submit: %w", req.Key, err)
					return
				}
				ids := make([]int32, 0, decodeTokens)
				var firstAt, prevAt time.Time
				var maxITL time.Duration
				for tok := range resp.Tokens {
					now := time.Now()
					if firstAt.IsZero() {
						firstAt = now
					} else if itl := now.Sub(prevAt); itl > maxITL {
						maxITL = itl
					}
					prevAt = now
					ids = append(ids, tok.ID)
				}
				if err := <-resp.Done; err != nil {
					errCh <- fmt.Errorf("%s stream: %w", req.Key, err)
					return
				}
				endAt := time.Now()
				ttft := firstAt.Sub(submitAt)
				e2e := endAt.Sub(submitAt)
				var tpot time.Duration
				if len(ids) >= 2 {
					tpot = (e2e - ttft) / time.Duration(len(ids)-1)
				}
				obsCh <- ppBenchObservation{
					Key:              req.Key,
					Warm:             req.Warm,
					PromptTokens:     len(req.Prompt),
					IdealCached:      req.IdealCached,
					TTFT:             ttft,
					E2E:              e2e,
					TPOT:             tpot,
					MaxITL:           maxITL,
					CompletionTokens: len(ids),
					OutputSHA256:     hashTokenIDs(ids),
				}
			}
		}(sessionReqs)
	}
	wg.Wait()
	wall := time.Since(wallStart)
	close(obsCh)
	close(errCh)
	for err := range errCh {
		t.Fatalf("workload error: %v", err)
	}

	var hitsAfter, totAfter uint64
	if counterFn != nil {
		hitsAfter, totAfter = counterFn()
	}
	obs := make([]ppBenchObservation, 0, totalReqs)
	for o := range obsCh {
		obs = append(obs, o)
	}
	return summarizePPBenchRound(obs, wall, decodeTokens, hitsAfter-hitsBefore, totAfter-totBefore)
}

func logPPBenchVerdict(t *testing.T, title string, v ppBenchVerdict) {
	t.Helper()
	t.Logf("%s (R=%d): pass=%v (%s)", title, v.Rounds, v.Pass, v.Reason)
	t.Logf("  TTFT p50:      base=%.2fms cand=%.2fms speedup=%.3fx CI95=[%.3fx, %.3fx]",
		v.BaseTTFTP50MS, v.CandTTFTP50MS, v.TTFTP50Speedup, v.TTFTP50CI95[0], v.TTFTP50CI95[1])
	t.Logf("  TTFT p99:      base=%.2fms cand=%.2fms speedup=%.3fx CI95=[%.3fx, %.3fx]",
		v.BaseTTFTP99MS, v.CandTTFTP99MS, v.TTFTP99Speedup, v.TTFTP99CI95[0], v.TTFTP99CI95[1])
	t.Logf("  Warm TTFT p50: base=%.2fms cand=%.2fms speedup=%.3fx CI95=[%.3fx, %.3fx]",
		v.BaseWarmTTFTP50MS, v.CandWarmTTFTP50MS, v.WarmTTFTP50Ratio, v.WarmTTFTP50CI95[0], v.WarmTTFTP50CI95[1])
	t.Logf("  Warm TTFT p99: base=%.2fms cand=%.2fms speedup=%.3fx CI95=[%.3fx, %.3fx]",
		v.BaseWarmTTFTP99MS, v.CandWarmTTFTP99MS, v.WarmTTFTP99Ratio, v.WarmTTFTP99CI95[0], v.WarmTTFTP99CI95[1])
	t.Logf("  E2E p50:       base=%.2fms cand=%.2fms speedup=%.3fx CI95=[%.3fx, %.3fx]",
		v.BaseE2EP50MS, v.CandE2EP50MS, v.E2EP50Speedup, v.E2EP50CI95[0], v.E2EP50CI95[1])
	t.Logf("  TPOT p99:      base=%.3fms cand=%.3fms ratio=%.3fx CI95=[%.3fx, %.3fx] (non-reg floor >= %.2fx)",
		v.BaseTPOTP99MS, v.CandTPOTP99MS, v.TPOTP99Ratio, v.TPOTP99CI95[0], v.TPOTP99CI95[1], 1-ppBenchTPOTTol)
	t.Logf("  MaxITL / SLO:  baseMaxITL=%.2fms candMaxITL=%.2fms | SLO(TTFT<=%v,ITL<=%v) base=%.1f%%(%.2f req/s) cand=%.1f%%(%.2f req/s)",
		v.BaseMaxITLMS, v.CandMaxITLMS, ppBenchSLOTTFT, ppBenchSLOMaxITL,
		100*v.BaseSLOAttained, v.BaseGoodput, 100*v.CandSLOAttained, v.CandGoodput)
	t.Logf("  Hits / Parity: serverHit=%.4f idealBound=%.4f (violation=%v) | outputDiffs=%d candSelfDiffs=%d baseSpread=%d divergent=%v",
		v.CandServerHitRate, v.IdealHitRate, v.HitRateBoundViolation, v.CandMaxOutputDiffs, v.CandSelfMaxPairwiseDiffs, v.BaselineMaxPairwiseDiffs, v.DivergentKeys)
}

// TestServePPWavePPBenchNative executes Stage 2 paired ABBA timing on 1x GB10
// for Claim C1 (P=2 WavePP prefix reuse ON vs P=2 cold prefill), including:
//   - A/A null control (P=2 cold vs P=2 cold, MUST fail -min-speedup 1.02),
//   - C1 sequential (c=1) and concurrent multi-turn (c=4),
//   - MultiBlockNodes=true arm (c=4),
//   - P=1 cold vs P=1 prefix-cache context reference (explicitly NOT a claim
//     that 1x GB10 P=2 beats P=1; multi-GPU PP scaling stays deferred),
//   - planted false-win rejection (corrupted stage-1 pool block).
//
// Timed runs run with DebugInvariants=false and no budget.Ledger; a separate
// TestServePPWavePPBenchDebugSweep verifies live invariants and zero-leak drain
// on the exact same workload.
func TestServePPWavePPBenchNative(t *testing.T) {
	dev := requirePPNativeEnv(t, ppWavePPBenchEnv)

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	modelDir := resolvePPFidelityModelDir(t)
	const (
		slots     = 8
		maxSeqLen = 2048
	)
	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen
	if cfg.NumHiddenLayers < 16 {
		t.Fatalf("expected >= 16 layers, got %d", cfg.NumHiddenLayers)
	}

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	workload := buildPPBenchWorkload(int32(cfg.BOSTokenID), cfg.VocabSize, ppBenchSessions, ppBenchTurnsPerSession)

	newP2 := func(t *testing.T, prefixOn, multiBlock bool) *servePPStep {
		t.Helper()
		snap := ppFidelitySnapshot(t, slots, prefixOn, 512)
		ranges := []serveLayerRange{{0, 6}, {6, cfg.NumHiddenLayers}}
		pp, err := newServePPStepWithStages([]*cuda.Device{dev, dev}, []*GPUModelWeights{w, w}, nil, cfg, slots, snap, ranges)
		if err != nil {
			t.Fatalf("newServePPStepWithStages: %v", err)
		}
		if prefixOn {
			// Unequal per-stage pool capacities (320 blocks for 6 layers, 256 blocks
			// for 10 layers): matches P=1's servePrefixPoolBlocks=256 bottleneck while
			// holding all 240 workload blocks cleanly.
			if err := pp.enableWavePP(nil, servePPWavePPConfig{
				StageBlocks:     []int{320, 256},
				StageFloors:     []int{1, 1},
				BlockSize:       ppBenchBlockSize,
				MultiBlockNodes: multiBlock,
				DebugInvariants: false, // timed run; separate sweep checks invariants
			}); err != nil {
				_ = pp.close()
				t.Fatalf("enableWavePP: %v", err)
			}
		}
		return pp
	}

	waveCounters := func(pp *servePPStep) func() (uint64, uint64) {
		return func() (uint64, uint64) {
			h, tot, _ := pp.wavepp.counters()
			return h, tot
		}
	}

	resetWave := func(t *testing.T, pp *servePPStep) {
		t.Helper()
		if err := pp.wavepp.drainAndVerify(); err != nil {
			t.Fatalf("wavepp reset drainAndVerify: %v", err)
		}
	}

	runPaired := func(t *testing.T, rounds int, seed uint64, runA, runB func() ppBenchRoundMetrics) ([]ppBenchRoundMetrics, []ppBenchRoundMetrics) {
		t.Helper()
		rng := rand.New(rand.NewPCG(seed, seed^0xa5a5a5a5))
		base := make([]ppBenchRoundMetrics, rounds)
		cand := make([]ppBenchRoundMetrics, rounds)
		for r := range rounds {
			if rng.IntN(2) == 0 {
				base[r] = runA()
				cand[r] = runB()
			} else {
				cand[r] = runB()
				base[r] = runA()
			}
		}
		return base, cand
	}

	// Build and warm CUDA graphs on P=2 cold and P=2 WavePP once before timing.
	ppCold := newP2(t, false, false)
	defer ppCold.close()
	ppWave := newP2(t, true, false)
	defer ppWave.close()

	// verifyCrossPlanLogprob checks any key where a cached WavePP suffix GEMM
	// shape (64 rows) flipped a near-tie greedy token vs cold prefill (512+
	// rows), verifying via nvidia/x/nn/logprob that the per-token
	// log-probability difference stays within BF16 cross-plan spread (<=0.08
	// nats) rather than reflecting cache corruption (FM2=0.72, FM1=16.02 nats).
	verifyCrossPlanLogprob := func(t *testing.T, candPP *servePPStep, v *ppBenchVerdict) {
		t.Helper()
		if v.Pass || v.TruncatedViolation || v.HitRateBoundViolation || v.CandSelfMaxPairwiseDiffs > v.BaselineMaxPairwiseDiffs {
			return
		}
		if !(v.TPOTP99CI95[0] >= 1-ppBenchTPOTTol) || !(v.TTFTP50CI95[0] >= ppBenchMinSpeedup) {
			return
		}
		if len(v.DivergentKeys) == 0 {
			return
		}
		reqByKey := make(map[string]ppBenchRequest)
		for _, sess := range workload {
			for _, req := range sess {
				reqByKey[req.Key] = req
			}
		}
		sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: "raw", Sampling: logprob.Sampling{Method: "argmax"}}
		const maxBF16CrossPlanNats = 0.08
		for _, key := range v.DivergentKeys {
			req, ok := reqByKey[key]
			if !ok {
				t.Fatalf("unknown divergent key %q", key)
			}
			// Generate cold P=2 baseline continuation for req.Prompt.
			coldToks := runServeLoopGreedy(t, ppCold, slots, maxSeqLen, [][]int32{req.Prompt}, ppBenchDecodeTokens)[0]
			fullToks := append([]int32(nil), req.Prompt...)
			fullToks = append(fullToks, coldToks...)
			coldRes, err := teacherForceServePPCompletion(ctx, ppCold, 9001, 0, fullToks, len(req.Prompt), 512, nil, false, sc)
			if err != nil {
				t.Fatalf("verifyCrossPlanLogprob cold %s: %v", key, err)
			}
			resetWave(t, candPP)
			// Warm prior turns of req.Session so candPP restores the exact prefix.
			for turn := 0; turn < req.Turn; turn++ {
				if err := warmServePPWavePPPrompt(ctx, candPP, int64(9100+turn), 0, workload[req.Session][turn].Prompt, 512); err != nil {
					t.Fatalf("verifyCrossPlanLogprob warm %s turn %d: %v", key, turn, err)
				}
			}
			waveRes, err := teacherForceServePPCompletion(ctx, candPP, 9200, 1, fullToks, len(req.Prompt), 512, nil, true, sc)
			if err != nil {
				t.Fatalf("verifyCrossPlanLogprob wave %s: %v", key, err)
			}
			resetWave(t, candPP)
			seq := logprob.Sequence{ID: key, TokenIDs: fullToks, PromptLen: len(req.Prompt)}
			coldRec := newPPFidelityRecord("p2-cold-check", "bench", nil, seq, logprob.Config{WeightDType: "bf16"}, coldRes.Positions)
			waveRec := newPPFidelityRecord("p2-wavepp-check", "bench", nil, seq, logprob.Config{PrefixCache: true, WeightDType: "bf16"}, waveRes.Positions)
			al, err := logprob.Align(coldRec, waveRec)
			if err != nil {
				t.Fatalf("verifyCrossPlanLogprob Align(%s): %v", key, err)
			}
			vals, pos := al.AbsDeltas()
			sum := logprob.Summarize(vals, pos, maxBF16CrossPlanNats)
			t.Logf("  cross-plan logprob check %s (cached=%d/%d): mean=%.4g p99=%.4g max=%.4g@%d over=%d (limit=%.2f nats)",
				key, waveRes.CachedTokens, len(req.Prompt), sum.Mean, sum.P99, sum.Max, sum.MaxPos, sum.Over, maxBF16CrossPlanNats)
			if len(al.Missing) > 0 || sum.NaN > 0 || sum.Inf > 0 || sum.Max > maxBF16CrossPlanNats {
				v.Reason = fmt.Sprintf("divergent key %s failed cross-plan logprob check (max=%.4g > %.2f nats)", key, sum.Max, maxBF16CrossPlanNats)
				return
			}
		}
		v.Pass = true
		v.Reason = fmt.Sprintf("ok (%d cross-plan near-tie keys verified <= %.2f nats via logprob)", len(v.DivergentKeys), maxBF16CrossPlanNats)
	}

	// Untimed warmup pass to capture CUDA graphs on both arms cleanly.
	_ = runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
	_ = runPPBenchWorkload(t, ctx, ppWave, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, waveCounters(ppWave))
	resetWave(t, ppWave)

	// -------------------------------------------------------------------------
	// 1. A/A Null Control: P=2 cold vs P=2 cold (R=7 randomized rounds, c=4).
	//    MUST yield ~1.00x and FAIL min-speedup 1.02.
	// -------------------------------------------------------------------------
	t.Run("AA_Null_P2Cold_vs_P2Cold_c4", func(t *testing.T) {
		base, cand := runPaired(t, 7, 101,
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
			},
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
			},
		)
		v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 101)
		logPPBenchVerdict(t, "A/A NULL P=2 cold vs P=2 cold (c=4)", v)
		if v.Pass {
			t.Fatalf("A/A null control falsely passed min-speedup %.2f! %+v", ppBenchMinSpeedup, v)
		}
	})

	// -------------------------------------------------------------------------
	// 2. Primary Claim C1 (c=1 sequential): P=2 WavePP ON vs P=2 cold (R=7).
	// -------------------------------------------------------------------------
	t.Run("C1_P2WavePP_vs_P2Cold_c1", func(t *testing.T) {
		base, cand := runPaired(t, 7, 202,
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 1, ppBenchDecodeTokens, nil)
			},
			func() ppBenchRoundMetrics {
				resetWave(t, ppWave)
				m := runPPBenchWorkload(t, ctx, ppWave, slots, maxSeqLen, workload, 1, ppBenchDecodeTokens, waveCounters(ppWave))
				resetWave(t, ppWave)
				return m
			},
		)
		v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 202)
		verifyCrossPlanLogprob(t, ppWave, &v)
		logPPBenchVerdict(t, "C1 P=2 WavePP vs P=2 cold (c=1)", v)
		if !v.Pass {
			t.Fatalf("C1 (c=1) failed gate: %s", v.Reason)
		}
	})

	// -------------------------------------------------------------------------
	// 3. Primary Claim C1 (c=4 concurrent multi-turn): P=2 WavePP ON vs P=2 cold (R=7).
	// -------------------------------------------------------------------------
	t.Run("C1_P2WavePP_vs_P2Cold_c4", func(t *testing.T) {
		base, cand := runPaired(t, 7, 303,
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
			},
			func() ppBenchRoundMetrics {
				resetWave(t, ppWave)
				m := runPPBenchWorkload(t, ctx, ppWave, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, waveCounters(ppWave))
				resetWave(t, ppWave)
				return m
			},
		)
		v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 303)
		verifyCrossPlanLogprob(t, ppWave, &v)
		logPPBenchVerdict(t, "C1 P=2 WavePP vs P=2 cold (c=4)", v)
		if !v.Pass {
			t.Fatalf("C1 (c=4) failed gate: %s", v.Reason)
		}
	})

	// -------------------------------------------------------------------------
	// 4. MultiBlockNodes=true arm: P=2 WavePP MultiBlock vs P=2 cold (R=5, c=4).
	// -------------------------------------------------------------------------
	t.Run("C1_P2WavePP_MultiBlock_vs_P2Cold_c4", func(t *testing.T) {
		ppMulti := newP2(t, true, true)
		defer ppMulti.close()
		_ = runPPBenchWorkload(t, ctx, ppMulti, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, waveCounters(ppMulti))
		resetWave(t, ppMulti)

		base, cand := runPaired(t, 5, 404,
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
			},
			func() ppBenchRoundMetrics {
				resetWave(t, ppMulti)
				m := runPPBenchWorkload(t, ctx, ppMulti, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, waveCounters(ppMulti))
				resetWave(t, ppMulti)
				return m
			},
		)
		v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 404)
		verifyCrossPlanLogprob(t, ppMulti, &v)
		logPPBenchVerdict(t, "C1 P=2 WavePP MultiBlock vs P=2 cold (c=4)", v)
		if !v.Pass {
			t.Fatalf("C1 MultiBlock (c=4) failed gate: %s", v.Reason)
		}
	})

	// -------------------------------------------------------------------------
	// 5. Context Reference: P=1 cold vs P=1 prefix-cache ON (R=5, c=4).
	//    Reported strictly as single-GPU 2-stage overhead context (NO claim that
	//    1x GB10 P=2 beats P=1; multi-GPU PP scaling stays deferred).
	// -------------------------------------------------------------------------
	t.Run("Context_P1PrefixCache_vs_P1Cold_c4", func(t *testing.T) {
		p1ColdSnap := ppFidelitySnapshot(t, slots, false, 512)
		p1ColdStep, err := newServeStepWithSettings(dev, nil, w, cfg, slots, p1ColdSnap)
		if err != nil {
			t.Fatalf("newServeStep(P=1 cold): %v", err)
		}
		defer p1ColdStep.close()
		p1ColdDev := &ppBenchP1Device{step: p1ColdStep, snapshot: p1ColdSnap, prefixOn: false}

		p1CacheSnap := ppFidelitySnapshot(t, slots, true, 512)
		p1CacheStep, err := newServeStepWithSettings(dev, nil, w, cfg, slots, p1CacheSnap)
		if err != nil {
			t.Fatalf("newServeStep(P=1 prefix): %v", err)
		}
		defer p1CacheStep.close()
		if p1CacheStep.prefixGPU == nil {
			if err := p1CacheStep.initPrefixCache(nil, "lru"); err != nil {
				t.Fatalf("initPrefixCache: %v", err)
			}
		}
		p1CacheDev := &ppBenchP1Device{step: p1CacheStep, snapshot: p1CacheSnap, prefixOn: true}

		// Warm CUDA graphs before timing.
		_ = runPPBenchWorkload(t, ctx, p1ColdDev, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
		_ = runPPBenchWorkload(t, ctx, p1CacheDev, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, p1CacheDev.counters)
		p1CacheDev.resetPrefixCache()

		base, cand := runPaired(t, 5, 505,
			func() ppBenchRoundMetrics {
				return runPPBenchWorkload(t, ctx, p1ColdDev, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, nil)
			},
			func() ppBenchRoundMetrics {
				p1CacheDev.resetPrefixCache()
				m := runPPBenchWorkload(t, ctx, p1CacheDev, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, p1CacheDev.counters)
				p1CacheDev.resetPrefixCache()
				return m
			},
		)
		v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 505)
		logPPBenchVerdict(t, "CONTEXT ONLY P=1 prefix-cache vs P=1 cold (c=4, 1x GB10 overhead ref)", v)
	})

	// -------------------------------------------------------------------------
	// 6. Planted False-Win Mutant: corrupt a cached stage-1 GPU pool block on
	//    the fast WavePP candidate -> timed output gate MUST reject it even
	//    though TTFT is faster.
	// -------------------------------------------------------------------------
	t.Run("PlantedFalseWin_Stage1PoolCorrupt_Rejected", func(t *testing.T) {
		subWorkload := workload[:1] // single 4-turn session for fast deterministic check
		base := []ppBenchRoundMetrics{
			runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, subWorkload, 1, ppBenchDecodeTokens, nil),
			runPPBenchWorkload(t, ctx, ppCold, slots, maxSeqLen, subWorkload, 1, ppBenchDecodeTokens, nil),
		}
		resetWave(t, ppWave)
		// Run turn 0 cleanly to populate stage 1 pool, then corrupt block 0 on stage 1
		// before running warm turns 1..3.
		_ = runPPBenchWorkload(t, ctx, ppWave, slots, maxSeqLen, [][]ppBenchRequest{subWorkload[0][:1]}, 1, ppBenchDecodeTokens, waveCounters(ppWave))
		poolBlk, ok := ppWave.wavepp.firstCachedPoolBlock(1, subWorkload[0][1].Prompt)
		if !ok {
			t.Fatal("expected cached block on stage 1 for turn 1")
		}
		if err := ppWave.waveppPools[1].corruptPoolBlock(ppWave.stages[1], poolBlk); err != nil {
			t.Fatalf("corruptPoolBlock: %v", err)
		}
		candWarm := runPPBenchWorkload(t, ctx, ppWave, slots, maxSeqLen, [][]ppBenchRequest{subWorkload[0][1:]}, 1, ppBenchDecodeTokens, waveCounters(ppWave))
		// Compare turn 1..3 outputs against baseline's turn 1..3 outputs.
		baseWarm := base[0]
		baseWarm.Outputs = map[string]string{
			subWorkload[0][1].Key: base[0].Outputs[subWorkload[0][1].Key],
			subWorkload[0][2].Key: base[0].Outputs[subWorkload[0][2].Key],
			subWorkload[0][3].Key: base[0].Outputs[subWorkload[0][3].Key],
		}
		v := ppBenchComparePaired([]ppBenchRoundMetrics{baseWarm}, []ppBenchRoundMetrics{candWarm}, ppBenchMinSpeedup, ppBenchTPOTTol, 606)
		t.Logf("PlantedFalseWin stage1 poolBlk=%d: pass=%v reason=%q outputDiffs=%d (baseSpread=%d)",
			poolBlk, v.Pass, v.Reason, v.CandMaxOutputDiffs, v.BaselineMaxPairwiseDiffs)
		if v.Pass || v.CandMaxOutputDiffs == 0 {
			t.Fatalf("PLANTED FALSE WIN SURVIVED: %+v", v)
		}
		resetWave(t, ppWave)
	})
}

// TestServePPWavePPBenchDebugSweep runs the exact c=4 multi-turn benchmark
// workload with DebugInvariants=true and a budget.Ledger to verify zero
// invariant violations and zero leaked pins/blocks at drain (kept separate from
// timed runs so debug checks never distort latency).
func TestServePPWavePPBenchDebugSweep(t *testing.T) {
	dev := requirePPNativeEnv(t, ppWavePPBenchEnv)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	modelDir := resolvePPFidelityModelDir(t)
	const (
		slots     = 8
		maxSeqLen = 2048
	)
	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	workload := buildPPBenchWorkload(int32(cfg.BOSTokenID), cfg.VocabSize, ppBenchSessions, ppBenchTurnsPerSession)

	for _, multiBlock := range []bool{false, true} {
		name := "single-block"
		if multiBlock {
			name = "multi-block"
		}
		t.Run(name, func(t *testing.T) {
			snap := ppFidelitySnapshot(t, slots, true, 512)
			ranges := []serveLayerRange{{0, 6}, {6, cfg.NumHiddenLayers}}
			pp, err := newServePPStepWithStages([]*cuda.Device{dev, dev}, []*GPUModelWeights{w, w}, nil, cfg, slots, snap, ranges)
			if err != nil {
				t.Fatalf("newServePPStepWithStages: %v", err)
			}
			defer pp.close()

			ledger := new(budget.Ledger)
			if err := pp.enableWavePP(nil, servePPWavePPConfig{
				StageBlocks:     []int{320, 256},
				StageFloors:     []int{1, 1},
				BlockSize:       ppBenchBlockSize,
				MultiBlockNodes: multiBlock,
				DebugInvariants: true,
				Ledger:          ledger,
			}); err != nil {
				t.Fatalf("enableWavePP: %v", err)
			}

			m := runPPBenchWorkload(t, ctx, pp, slots, maxSeqLen, workload, 4, ppBenchDecodeTokens, func() (uint64, uint64) {
				h, tot, _ := pp.wavepp.counters()
				return h, tot
			})
			t.Logf("debug sweep (%s, waveppDebugBuild=%v): reqs=%d serverHit=%.4f idealBound=%.4f wall=%.2fs",
				name, waveppDebugBuild, m.Requests, m.ServerHitRate, m.IdealHitRate, m.WallSec)
			if m.ServerHitRate > m.IdealHitRate+1e-9 {
				t.Fatalf("serverHit=%.4f > idealBound=%.4f", m.ServerHitRate, m.IdealHitRate)
			}
			if err := pp.wavepp.drainAndVerify(); err != nil {
				t.Fatalf("drainAndVerify: %v", err)
			}
			for _, res := range []string{"tree-pin", "stage-lease", "escrow-free", "escrow-victim", "cache-pin", "seq-alloc"} {
				if got := ledger.Outstanding(res); got != 0 {
					t.Fatalf("after drain ledger %q outstanding=%d, want 0", res, got)
				}
			}
		})
	}
}
