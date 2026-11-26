//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	"os"
	"sync"
	"time"
)

// serveBackend runs the continuous scheduler on the bfloat16 serving step.
// Its serveLoop packs and schedules the steps; serveCUDADevice runs them on
// the step. See serveLoop for how prompts share decode steps.
//
// With serve.green_decode_sms set, decode steps carry only decode rows and
// run on a decode green context, and prompts run in prefill-only steps on
// a prefill green context at the same time; see serveGreen.
type serveBackend struct {
	serveLoop
	engine *ModelEngine
	cfg    Config
	step   *serveStep
	// green, when serve.green_decode_sms is set, runs prefill steps on
	// their own green context beside the decode steps on step's.
	green *serveGreen
	// desc, when set, plans every step as a descriptor; see runStep.
	desc     *serveDescPlanner
	settings *servesettings.Manager

	// autotuneStop, if set, cancels the background autotune round and
	// waits for it; see startAutotune.
	autotuneStop func()
	// regime, if set, watches the request load; see startRegimeWatch.
	regime *serveRegimeWatcher
	// drafter, if set, drafts speculative steps in place of the n-gram
	// history; see setDrafter. speculating is set while a speculative
	// step runs.
	drafter      serveDrafter
	drafterClose func() error
	speculating  bool

	// sandbox, once built, swaps the serving step's serve.cu; see
	// kernelSandbox.
	sandboxMu sync.Mutex
	sandbox   *kernelSandbox
	// Protected by stepMu. Set only after shutdown reaches step cleanup.
	samplerCleanupRetry bool
}

func newServeBackend(engine *ModelEngine, cfg Config, slots int) (*serveBackend, error) {
	snapshot := defaultServeSettingsSnapshot()
	if cfg.Settings != nil {
		snapshot = cfg.Settings.Snapshot()
	} else if cfg.ServeStepLogPath != "" {
		bootstrap := *snapshot
		bootstrap.Tracing.StepLogPath = cfg.ServeStepLogPath
		snapshot = &bootstrap
	}
	t, err := effectiveServeTracingSettings(snapshot)
	if err != nil {
		return nil, err
	}
	opts := cfg.FlightRecorder.withDefaults()
	if cfg.Settings != nil {
		var err error
		opts, err = flightOptionsFromSettings(snapshot, opts)
		if err != nil {
			return nil, err
		}
	}
	flight := opts.Dir != ""
	if flight {
		if err := opts.validate(); err != nil {
			return nil, err
		}
	}
	if engine.weights.fp8 && snapshot.Model.WeightDType != "fp8" {
		return nil, fmt.Errorf("serve.weight_dtype bf16 contradicts prequantized fp8 weights")
	}
	if mapped := engine.weights.mapped != nil; mapped != snapshot.Model.MMapWeights {
		return nil, fmt.Errorf("model.mmap_weights=%t contradicts an engine whose weights are mapped=%t", snapshot.Model.MMapWeights, mapped)
	}
	traced := cfg.TraceRequests.Enabled || t.RequestsEnabled || flight
	var step *serveStep
	if snapshot.Model.TensorParallel == 2 {
		step, err = newServeTPStepWithSettingsIKET(engine.dev, engine.memory, engine.weights, engine.mCfg, slots, snapshot, traced)
	} else {
		step, err = newServeStepWithSettingsIKET(engine.dev, engine.memory, engine.weights, engine.mCfg, slots, snapshot, traced)
	}

	if err != nil {
		return nil, err
	}
	if snapshot.Compiler.FP8Exact {
		greenSplit, err := servesettings.ParseGreenSplit(snapshot.Scheduler.GreenDecodeSMs)
		if err != nil {
			return nil, errors.Join(err, step.close())
		}
		if !step.fp8 || step.mega == nil || step.mega.fnM8 == nil || !step.mega.head || step.nvfp4KV ||
			step.tp != nil || slots > exactFP8Width || step.maxRows < exactFP8Width || cfg.Logprobs != nil ||
			snapshot.Compiler.StepPlan || serveDescriptorOptionsFromFlags().enabled || !greenSplit.Off() ||
			snapshot.Model.SpecNgram != 0 || snapshot.Model.SpecDraftPath != "" || cfg.SpecDraftPath != "" {
			return nil, errors.Join(errors.New("serve fp8 exact requires FP8, M8 with the megakernel head, and at most eight slots without descriptors, logprobs, green contexts, or speculation"), step.close())
		}
		step.exactFP8 = true
	}
	step.logprobSink = cfg.Logprobs
	green, err := openServeGreen(engine.dev, engine.memory, step, snapshot)
	if err != nil {
		return nil, err
	}
	if traced && step.iket == nil {
		ring := cfg.TraceRequests.withDefaults().Ring
		if flight {
			ring = opts.Ring
		}
		if err := step.enableRequestTrace(ring); err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if flight {
		if err := step.enableFlightRecorder(slots, opts); err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if flight && opts.Reproducers {
		hash, err := serveModelHash(cfg.ModelPath, engine.mCfg)
		if err == nil {
			err = step.enableReproducers(opts.Dir, opts.ReproducerKV, hash, opts.StepThreshold, opts.PerMinute, func(err error) { fmt.Fprintln(os.Stderr, "serve reproducers:", err) })
		}
		if err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if t.StepLogPath != "" {
		if err := step.setStepLog(t.StepLogPath); err != nil {
			_ = closeServeStep(green, step)
			return nil, err
		}
	}
	if t.Telemetry {
		bus, busErr := engine.dev.Raw().PCIBusId()
		step.telemetry = openGPUMonitor(bus, busErr, os.Stderr)
		step.telemetry.reportUnavailable()
	}
	b := &serveBackend{engine: engine, cfg: cudaServingConfig(engine, cfg), step: step, green: green}
	b.initServeLoop(slots, snapshot.Prefill.SyncDetokenize)
	if *servePrefillSplitFlag != "" {
		// Splits run without a cache, so that the KV of a split
		// prompt is computed fresh at the boundaries they set.
		var err error
		if snapshot.Prefill.PrefixCache {
			err = fmt.Errorf("-serve-prefill-split needs serve.prefix_cache off")
		} else {
			b.splits, err = readPrefillSplits(*servePrefillSplitFlag)
		}
		if err != nil {
			_ = closeServeStep(green, step)
			return nil, fmt.Errorf("-serve-prefill-split: %w", err)
		}
	}
	if green != nil {
		b.startGreen()
	}
	if err := b.initDescriptors(serveDescriptorOptionsFromFlags(), cfg.ModelPath); err != nil {
		_ = closeServeStep(green, step)
		return nil, err
	}
	if err := b.startRegimeWatch(snapshot.Compiler); err != nil {
		_ = b.desc.close()
		_ = step.close()
		return nil, err
	}
	b.startAutotune(snapshot.Compiler)
	if cfg.SpecDraftPath != "" {
		dm, err := newServeDraftModel(engine, cfg.SpecDraftPath, cfg.SpecDraftK, slots)
		if err != nil {
			b.Close()
			return nil, err
		}
		b.setDrafter(dm)
		b.drafterClose = dm.Close
		if !step.eager {
			if err := engine.dev.WithContext(func() error {
				for _, sh := range specBatchVerifyShapes(dm.k, dm.MaxSlots()) {
					if _, err := step.graph(sh); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				b.Close()
				return nil, fmt.Errorf("serve step: prepare draft verification graphs: %w", err)
			}
		}
	}
	return b, nil
}

// initServeLoop readies b's loop to run steps over slots KV slots on b's
// step. With syncDetok set, steps decode each token they produce.
func (b *serveBackend) initServeLoop(slots int, syncDetok bool) {
	b.initLoop(serveCUDADevice{b}, slots)
	b.maxSeqLen = b.step.cfg.MaxSeqLen
	b.eos = b.cfg.IsEOS
	b.promptTokens = func(st *continuousbatch.State) ([]int32, error) {
		return prefillTokens(b.cfg, b.engine.tokenizer, st)
	}
	if b.engine != nil && b.engine.tokenizer != nil {
		b.detok = func(id int32) (string, error) { return b.engine.tokenizer.Decode([]int32{id}) }
	}
	b.syncDetok = syncDetok
	if b.green != nil {
		b.prefillWorker = b.green.worker.kick
	}
}

// samples reports whether the serve step draws sampled requests' tokens
// on the device: it does unless steps run as descriptors, which carry no
// sampling parameters. Tensor-parallel steps sample full-vocabulary logits
// on rank 0 with the same request parameters as single-rank steps.
func (b *serveBackend) samples() bool { return b.desc == nil && !b.step.exactFP8 }

// tracesRequests reports whether the steps trace the requests that ask.
func (b *serveBackend) tracesRequests() bool { return b.step.reqTrace != nil }

func (b *serveBackend) Close() {
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		b.stepMu.Lock()
		defer b.stepMu.Unlock()
		if b.samplerCleanupRetry {
			if err := b.step.close(); err != nil {
				fmt.Fprintln(os.Stderr, "serve backend sampler cleanup retry:", err)
			}
			b.samplerCleanupRetry = b.step.tp != nil && b.step.tp.gpuvis != nil && b.step.tp.gpuvis.sampler.close != nil
		}
		return
	}
	b.stop()
	if b.autotuneStop != nil {
		b.autotuneStop()
	}
	if b.regime != nil {
		b.regime.close()
	}
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	if b.drafterClose != nil {
		if err := b.drafterClose(); err != nil {
			fmt.Fprintln(os.Stderr, "serve backend draft close:", err)
		}
		b.drafterClose = nil
	}
	_ = b.desc.close()
	if err := b.closeKernelSandbox(); err != nil {
		fmt.Fprintln(os.Stderr, "serve backend kernel sandbox close:", err)
	}
	if err := closeServeStep(b.green, b.step); err != nil {
		fmt.Fprintln(os.Stderr, "serve backend close:", err)
		b.samplerCleanupRetry = b.step != nil && b.step.tp != nil && b.step.tp.gpuvis != nil && b.step.tp.gpuvis.sampler.close != nil
	}
}

func (b *serveBackend) observeRequest(o continuousbatch.RequestObservation) {
	if b.regime != nil {
		b.regime.observe(o)
	}
	if b.step.reqTrace != nil && b.step.reqTrace.flight != nil {
		b.step.reqTrace.flight.observe(o)
	}
}

// serveCUDADevice runs a serveBackend's steps on its serving step, or on
// its descriptor executor when steps run as descriptors.
type serveCUDADevice struct{ b *serveBackend }

func (d serveCUDADevice) begin(ctx context.Context, decodeRows int) *servesettings.Snapshot {
	s := d.b.step
	snapshot := d.b.stepSnapshot(ctx)
	if snapshot == nil {
		snapshot = s.runtimeSnapshot
	}
	s.runtimeSnapshot = snapshot
	s.hostTiming = snapshot.Tracing.HostTiming
	s.traceTTFTStart = time.Time{}
	if decodeRows == 0 {
		s.traceITLStart = time.Time{}
	}
	return snapshot
}

func (d serveCUDADevice) label(l stepLabel) {
	s := d.b.step
	s.traceITLStart = l.itlStart
	if l.id == 0 {
		return
	}
	s.traceStepID = l.id
	s.traceTTFTStart = l.ttftStart
	s.traceDecodeRows, s.tracePromptRows = l.decodeRows, l.promptRows
	s.tracePhase = l.phase
}

func (d serveCUDADevice) promptRows(limit int) int { return d.b.step.faults.promptRows(limit) }

func (d serveCUDADevice) prefixCache() bool { return d.b.prefixCacheEnabled() }

func (d serveCUDADevice) preparePromptLocked(p *servePrompt, enabled bool) {
	d.b.preparePromptPrefixLocked(p, enabled)
}

func (d serveCUDADevice) queuePrefixStores(p *servePrompt, enabled bool) {
	d.b.queuePromptPrefixStores(p, enabled)
}

func (d serveCUDADevice) endPrompt(p *servePrompt) { d.b.endKVSession(p.ctx) }

func (d serveCUDADevice) releaseSlot(slot int) { d.b.releaseZeroCopySlot(slot) }

func (b *serveBackend) endKVSession(ctx context.Context) {
	if b.step != nil && b.step.prefixGPU != nil {
		b.step.prefixGPU.state.endBranch(ctx)
	}
}

// run runs the step on the descriptor executor when steps run as
// descriptors, and on the serving step otherwise, which takes its
// tensor-parallel, megakernel or plain path.
func (d serveCUDADevice) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error) {
	b := d.b
	var next []int32
	err := checkSampledStep(sample, b.desc != nil)
	switch {
	case err != nil:
	case b.step.exactFP8:
		if sample != nil {
			err = errors.New("serve step: exact FP8 requires greedy serving")
		} else {
			next, err = b.step.runExactFP8(ctx, rows, outputs, plan)
		}
	case sample != nil:
		next, err = b.step.runSampled(ctx, rows, outputs, sample, plan)
	default:
		next, err = b.runStep(ctx, rows, outputs, plan)
	}
	if err != nil {
		b.step.abortPrefixStep()
	}
	return next, err
}

func (d serveCUDADevice) timed() bool { return d.b.step.hostTiming || d.b.step.stepLog != nil }

func (d serveCUDADevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	s := d.b.step
	if s.stepLog == nil {
		return nil, serveGraphWarmStats{}
	}
	return s.lastExec, s.warmStats
}

func (d serveCUDADevice) noteHost(decode int, pack, detokenize, scheduler time.Duration) {
	s := d.b.step
	if !s.hostTiming {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	n := len(s.hostTimings)
	if n == 0 {
		return
	}
	ht := &s.hostTimings[n-1]
	if decode >= 0 {
		ht.decode = decode
	}
	ht.pack += pack
	ht.detokenize += detokenize
	if scheduler >= 0 {
		ht.scheduler = scheduler
	}
}

func (d serveCUDADevice) logStep(rec *serveStepRecord) { d.b.step.stepLog.finishStep(rec) }

func (b *serveBackend) Release(state *continuousbatch.State) {
	if state != nil {
		if seq, ok := state.KV.(serveSequence); ok {
			if bd, ok := b.drafter.(serveBatchDrafter); ok {
				bd.Release(seq.slot, seq.gen)
			}
		}
	}
	b.serveLoop.Release(state)
}

func (d serveCUDADevice) speculate(ctx context.Context, states []*continuousbatch.State, results []continuousbatch.Result, owners []int, enter time.Time, schedGap time.Duration) bool {
	return !d.b.step.exactFP8 && d.b.trySpeculateBatch(ctx, states, results, owners, enter, schedGap)
}
