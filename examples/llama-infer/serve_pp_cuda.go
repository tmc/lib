//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// newServeStepLayerRange builds a serving step restricted to the half-open
// layer range [lo, hi) of cfg.NumHiddenLayers. Only stage lo==0 runs embed;
// only stage hi==cfg.NumHiddenLayers runs final-norm, lm-head and argmax.
// KV cache and per-layer weight buffers are allocated for [lo, hi) only.
func newServeStepLayerRange(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, lo, hi int, extra ...serveStepOption) (*serveStep, error) {
	opts := make([]serveStepOption, 0, 1+len(extra))
	opts = append(opts, serveWithLayerRange(lo, hi))
	opts = append(opts, extra...)
	return newServeStepWithSettings(dev, tracker, w, cfg, slots, snapshot, opts...)
}

// copyHiddenFrom copies the padded hidden-state rows written by src into s.x
// on the same device. Item 6 uses this synchronous single-device copy to test
// layer-range split equivalence; servePPHandoff below provides the
// event-ordered asynchronous hand-off.
func (s *serveStep) copyHiddenFrom(src *serveStep, rows int) error {
	if s == nil || src == nil {
		return fmt.Errorf("serve pp: nil stage in hidden-state copy")
	}
	if rows <= 0 || rows > s.maxRows || rows > src.maxRows {
		return fmt.Errorf("serve pp: copy %d rows outside [1,%d]", rows, min(s.maxRows, src.maxRows))
	}
	if s.cfg.HiddenSize != src.cfg.HiddenSize {
		return fmt.Errorf("serve pp: hidden size mismatch %d vs %d", s.cfg.HiddenSize, src.cfg.HiddenSize)
	}
	n := mega.PadRows(rows) * s.cfg.HiddenSize
	return s.dev.WithContext(func() error {
		return s.x.Slice(0, n).CopyDeviceToDevice(src.x.Slice(0, n))
	})
}

// readLogits copies the first outputs rows of s.logits to the host.
func (s *serveStep) readLogits(outputs int) ([]float32, error) {
	if !s.hasHead() {
		return nil, fmt.Errorf("serve pp: stage %s has no lm-head", s.layerRange)
	}
	if outputs <= 0 || outputs > serveOutputRows {
		return nil, fmt.Errorf("serve pp: read %d output rows outside [1,%d]", outputs, serveOutputRows)
	}
	n := outputs * s.cfg.VocabSize
	out := make([]float32, n)
	if err := s.dev.WithContext(func() error {
		return s.logits.Slice(0, n).CopyToHost(out)
	}); err != nil {
		return nil, err
	}
	return out, nil
}

func ppCurrentContext(dev *cuda.Device) (driver.Context, error) {
	var ctx driver.Context
	err := dev.WithContext(func() error {
		var err error
		ctx, err = driver.CtxGetCurrent()
		return err
	})
	return ctx, err
}

// servePPHandoff transfers padded hidden-state rows from src.x on src.stream
// to dst.x on dst.stream, ordered by a CUDA event recorded on src.stream and
// waited on by dst.stream.
//
// When src and dst share a device, enqueue uses CopyDeviceToDeviceAsync.
// When they reside on distinct devices, enqueue uses CopyFromPeerAsync
// (UNTESTED on single-GPU GB10).
type servePPHandoff struct {
	src, dst       *serveStep
	srcCtx, dstCtx driver.Context
	mode           servePPHandoffMode
	event          *cuda.Event
	// skipWaitMutant, set only by tests, omits dst.stream.WaitEvent(event)
	// so a delay-injected producer stream races with the consumer's copy.
	skipWaitMutant bool
	// handoffBF16Trunc and handoffScale, set only by tests, perturb the
	// transferred float32 hidden state on a synchronized host staging path to
	// measure logits-fidelity gate detection power.
	handoffBF16Trunc bool
	handoffScale     float64
}

func newServePPHandoff(src, dst *serveStep) (*servePPHandoff, error) {
	if src == nil || dst == nil {
		return nil, errors.New("serve pp handoff: nil stage")
	}
	if src.cfg.HiddenSize != dst.cfg.HiddenSize {
		return nil, fmt.Errorf("serve pp handoff: hidden size mismatch %d vs %d", src.cfg.HiddenSize, dst.cfg.HiddenSize)
	}
	if src.layerRange.hi != dst.layerRange.lo {
		return nil, fmt.Errorf("serve pp handoff: non-contiguous ranges %s -> %s", src.layerRange, dst.layerRange)
	}
	srcCtx, err := ppCurrentContext(src.dev)
	if err != nil {
		return nil, fmt.Errorf("serve pp handoff: source context: %w", err)
	}
	dstCtx, err := ppCurrentContext(dst.dev)
	if err != nil {
		return nil, fmt.Errorf("serve pp handoff: destination context: %w", err)
	}
	ev, err := src.dev.NewEvent()
	if err != nil {
		return nil, fmt.Errorf("serve pp handoff: event: %w", err)
	}
	mode := selectPPHandoffMode(src.dev.Ordinal(), dst.dev.Ordinal())
	if mode == ppHandoffPeerAsync && driver.HasCtxEnablePeerAccess() {
		// Best-effort P2P access; cuMemcpyPeerAsync falls back to host staging
		// when peer access is unavailable. UNTESTED on single-GPU GB10.
		_ = dst.dev.WithContext(func() error {
			_ = srcCtx.EnablePeerAccess(0)
			return nil
		})
	}
	return &servePPHandoff{
		src:    src,
		dst:    dst,
		srcCtx: srcCtx,
		dstCtx: dstCtx,
		mode:   mode,
		event:  ev,
	}, nil
}

// enqueue records the completion event on src.stream, waits on it from
// dst.stream (unless skipWaitMutant is set), and enqueues the async copy of
// rows padded hidden-state rows from src.x into dst.x on dst.stream.
func (h *servePPHandoff) enqueue(rows int) error {
	if rows <= 0 || rows > h.src.maxRows || rows > h.dst.maxRows {
		return fmt.Errorf("serve pp handoff: %d rows outside [1,%d]", rows, min(h.src.maxRows, h.dst.maxRows))
	}
	n := mega.PadRows(rows) * h.src.cfg.HiddenSize
	if err := h.src.dev.WithContext(func() error {
		return h.event.Record(h.src.stream)
	}); err != nil {
		return fmt.Errorf("serve pp handoff: record event: %w", err)
	}
	if h.handoffBF16Trunc || h.handoffScale != 0 {
		buf := make([]float32, n)
		if err := h.src.dev.WithContext(func() error {
			if err := h.src.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			return h.src.x.Slice(0, n).CopyToHost(buf)
		}); err != nil {
			return fmt.Errorf("serve pp handoff: fault copy to host: %w", err)
		}
		if h.handoffBF16Trunc {
			bf16TruncFloat32Slice(buf)
		}
		if h.handoffScale != 0 {
			scaleFloat32Slice(buf, 1+h.handoffScale)
		}
		return h.dst.dev.WithContext(func() error {
			if !h.skipWaitMutant {
				if err := h.dst.stream.WaitEvent(h.event); err != nil {
					return fmt.Errorf("serve pp handoff: wait event: %w", err)
				}
			}
			if err := h.dst.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			return h.dst.x.Slice(0, n).CopyFromHost(buf)
		})
	}
	return h.dst.dev.WithContext(func() error {
		if !h.skipWaitMutant {
			if err := h.dst.stream.WaitEvent(h.event); err != nil {
				return fmt.Errorf("serve pp handoff: wait event: %w", err)
			}
		}
		switch h.mode {
		case ppHandoffSameDeviceD2D:
			return h.dst.x.Slice(0, n).CopyDeviceToDeviceAsync(h.src.x.Slice(0, n), h.dst.stream)
		case ppHandoffPeerAsync:
			// UNTESTED on single-GPU GB10.
			nBytes := uint(n) * uint(unsafe.Sizeof(float32(0)))
			return h.dst.stream.WithHandle(func(raw driver.Stream) error {
				return h.dst.x.Ptr().CopyFromPeerAsync(h.dstCtx, h.src.x.Ptr(), h.srcCtx, nBytes, raw)
			})
		default:
			return fmt.Errorf("serve pp handoff: unsupported mode %v", h.mode)
		}
	})
}

func (h *servePPHandoff) close() error {
	if h == nil || h.event == nil {
		return nil
	}
	err := h.event.Close()
	h.event = nil
	return err
}

// servePPStep executes a synchronous pipeline-parallel serving step across
// contiguous layer stages, implementing stepDevice for serveLoop.
//
// Patterned on serveTPStep: when fewer physical GPUs than stages are visible,
// all stages run as distinct CUDA streams on dev0 with event-ordered D2D
// hand-offs. When distinct GPUs are provided, adjacent stages use
// CopyFromPeerAsync (UNTESTED on single-GPU GB10).
type servePPStep struct {
	mu             sync.Mutex
	cfg            ModelConfig
	slots          int
	snapshot       *servesettings.Snapshot
	stages         []*serveStep
	handoffs       []*servePPHandoff
	ownedDevs      []*cuda.Device
	stageDelay     []*serveFlightDelay
	wavepp         *servePPWavePP        // guarded by mu
	waveppPools    []*servePPStageKVPool // guarded by mu
	waveppAdmitErr error                 // guarded by mu
	lastStepErr    error                 // guarded by mu
}

var _ stepDevice = (*servePPStep)(nil)

// newServePPStep builds a synchronous numStages-stage pipeline over w.
// When explicitDevs is nil, all stages run on dev0 as distinct CUDA streams
// (each stage allocates its own stream and its own [lo, hi) KV cache).
// Multi-GPU stage weights require per-device weight slices via
// newServePPStepWithWeights (UNTESTED on single-GPU GB10).
func newServePPStep(dev0 *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, numStages int) (_ *servePPStep, err error) {
	ranges, err := partitionServeLayers(cfg.NumHiddenLayers, numStages)
	if err != nil {
		return nil, err
	}
	devs := make([]*cuda.Device, numStages)
	weights := make([]*GPUModelWeights, numStages)
	for i := range numStages {
		devs[i] = dev0
		weights[i] = w
	}
	return newServePPStepWithStages(devs, weights, tracker, cfg, slots, snapshot, ranges)
}

// newServePPStepWithStages builds a synchronous pipeline with explicit
// per-stage devices, weights and layer ranges.
func newServePPStepWithStages(devs []*cuda.Device, weights []*GPUModelWeights, tracker *cuda.Tracker, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, ranges []serveLayerRange) (_ *servePPStep, err error) {
	if len(ranges) < 2 {
		return nil, fmt.Errorf("serve pp: need at least 2 stages, got %d", len(ranges))
	}
	if len(devs) != len(ranges) || len(weights) != len(ranges) {
		return nil, fmt.Errorf("serve pp: mismatched lengths devs=%d weights=%d ranges=%d", len(devs), len(weights), len(ranges))
	}
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	for i, r := range ranges {
		if err := validateServeLayerRange(r, cfg.NumHiddenLayers); err != nil {
			return nil, err
		}
		if i == 0 && r.lo != 0 {
			return nil, fmt.Errorf("serve pp: first stage %s must start at 0", r)
		}
		if i > 0 && r.lo != ranges[i-1].hi {
			return nil, fmt.Errorf("serve pp: non-contiguous stages %s and %s", ranges[i-1], r)
		}
		if i == len(ranges)-1 && r.hi != cfg.NumHiddenLayers {
			return nil, fmt.Errorf("serve pp: last stage %s must end at %d", r, cfg.NumHiddenLayers)
		}
	}

	pp := &servePPStep{
		cfg:        cfg,
		slots:      slots,
		snapshot:   snapshot,
		stages:     make([]*serveStep, len(ranges)),
		handoffs:   make([]*servePPHandoff, len(ranges)-1),
		stageDelay: make([]*serveFlightDelay, len(ranges)),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, pp.close())
		}
	}()

	for i, r := range ranges {
		var tr *cuda.Tracker
		if devs[i].Ordinal() == devs[0].Ordinal() {
			tr = tracker
		}
		st, serr := newServeStepLayerRange(devs[i], tr, weights[i], cfg, slots, snapshot, r.lo, r.hi)
		if serr != nil {
			return nil, fmt.Errorf("serve pp: stage %d %s: %w", i, r, serr)
		}
		pp.stages[i] = st
	}
	for i := range len(ranges) - 1 {
		ho, herr := newServePPHandoff(pp.stages[i], pp.stages[i+1])
		if herr != nil {
			return nil, fmt.Errorf("serve pp: handoff %d->%d: %w", i, i+1, herr)
		}
		pp.handoffs[i] = ho
	}
	return pp, nil
}

// setStageDelay installs a deterministic globaltimer spin delay on stage's
// stream before its kernels run. Used by tests to verify that a hand-off
// missing its event wait reliably races and fails.
func (pp *servePPStep) setStageDelay(stage int, d time.Duration) error {
	if stage < 0 || stage >= len(pp.stages) {
		return fmt.Errorf("serve pp: stage %d out of range", stage)
	}
	if pp.stageDelay[stage] != nil {
		if err := pp.stageDelay[stage].close(); err != nil {
			return err
		}
		pp.stageDelay[stage] = nil
	}
	if d <= 0 {
		return nil
	}
	delay, err := pp.stages[stage].newFlightDelay(0, uint64(d.Nanoseconds()))
	if err != nil {
		return err
	}
	pp.stageDelay[stage] = delay
	return nil
}

// setSkipWaitMutant toggles the missing-event-wait mutant on all hand-offs.
func (pp *servePPStep) setSkipWaitMutant(skip bool) {
	for _, ho := range pp.handoffs {
		ho.skipWaitMutant = skip
	}
}

// setHandoffBF16Trunc toggles bfloat16 residual-stream truncation on all
// hand-offs, for logits-fidelity fault testing.
func (pp *servePPStep) setHandoffBF16Trunc(on bool) {
	for _, ho := range pp.handoffs {
		ho.handoffBF16Trunc = on
	}
}

// setHandoffScale sets a multiplicative perturbation (1+e) on all hand-offs,
// for logits-fidelity detection-power measurement. Zero disables it.
func (pp *servePPStep) setHandoffScale(e float64) {
	for _, ho := range pp.handoffs {
		ho.handoffScale = e
	}
}

// syncAll synchronizes every stage stream. Tests call this after a
// skipWaitMutant step so any delayed producer stream finishes before cleanup.
func (pp *servePPStep) syncAll() error {
	var err error
	for _, st := range pp.stages {
		if st == nil || st.stream == nil {
			continue
		}
		err = errors.Join(err, st.dev.WithContext(func() error {
			return st.stream.Synchronize(context.Background())
		}))
	}
	return err
}

func (pp *servePPStep) close() error {
	if pp == nil {
		return nil
	}
	var err error
	err = errors.Join(err, pp.syncAll())
	for i, d := range pp.stageDelay {
		if d != nil {
			err = errors.Join(err, d.close())
			pp.stageDelay[i] = nil
		}
	}
	for i, ho := range pp.handoffs {
		if ho != nil {
			err = errors.Join(err, ho.close())
			pp.handoffs[i] = nil
		}
	}
	for i, p := range pp.waveppPools {
		if p != nil {
			err = errors.Join(err, p.close())
			pp.waveppPools[i] = nil
		}
	}
	for i, st := range pp.stages {
		if st != nil {
			err = errors.Join(err, st.close())
			pp.stages[i] = nil
		}
	}
	for i, dev := range pp.ownedDevs {
		if dev != nil {
			err = errors.Join(err, dev.Close())
			pp.ownedDevs[i] = nil
		}
	}
	return err
}

// stepDevice implementation for servePPStep.

func (pp *servePPStep) begin(_ context.Context, _ int) *servesettings.Snapshot {
	return pp.snapshot
}

func (pp *servePPStep) label(stepLabel)                             {}
func (pp *servePPStep) promptRows(limit int) int                    { return limit }
func (pp *servePPStep) prefixCache() bool {
	pp.mu.Lock()
	w := pp.wavepp
	pp.mu.Unlock()
	return w != nil && pp.snapshot != nil && pp.snapshot.Prefill.PrefixCache
}
func (pp *servePPStep) preparePromptLocked(p *servePrompt, enabled bool) {
	pp.waveppPreparePromptLocked(p, enabled)
}
func (pp *servePPStep) queuePrefixStores(p *servePrompt, enabled bool) {
	pp.waveppQueueStores(p, enabled)
}
func (pp *servePPStep) endPrompt(p *servePrompt) {
	pp.waveppEndPrompt(p)
}
func (pp *servePPStep) timed() bool                                 { return false }
func (pp *servePPStep) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (pp *servePPStep) noteHost(int, time.Duration, time.Duration, time.Duration) {}
func (pp *servePPStep) logStep(*serveStepRecord)                                  {}
func (pp *servePPStep) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

// run executes one synchronous pipeline step across all stages, handing off
// hidden states via event-ordered async copies between stage streams and
// returning the last stage's output tokens.
func (pp *servePPStep) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, _ *serveStepTrace) ([]int32, error) {
	n := len(rows)
	if n == 0 || len(outputs) > serveOutputRows {
		return nil, fmt.Errorf("serve pp: %d rows, %d outputs", n, len(outputs))
	}
	pp.mu.Lock()
	defer pp.mu.Unlock()
	pp.lastStepErr = nil

	if pp.waveppAdmitErr != nil {
		err := pp.waveppAdmitErr
		pp.waveppAdmitErr = nil
		pp.lastStepErr = err
		for _, pool := range pp.waveppPools {
			pool.abortPending()
		}
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		pp.lastStepErr = err
		for _, pool := range pp.waveppPools {
			pool.abortPending()
		}
		return nil, err
	}

	numStages := len(pp.stages)
	shapes := make([]serveShape, numStages)
	execs := make([]*graph.Exec, numStages)

	// Phase 1: prepare host IO layouts and capture any missing CUDA graphs
	// before enqueueing cross-stream hand-off work.
	for i, st := range pp.stages {
		if n > st.maxRows {
			return nil, fmt.Errorf("serve pp: stage %d: %d rows exceeds maxRows %d", i, n, st.maxRows)
		}
		var stageOutputs []int
		if i == numStages-1 {
			stageOutputs = outputs
		}
		sh, err := st.layout(rows, stageOutputs)
		if err != nil {
			return nil, fmt.Errorf("serve pp: stage %d layout: %w", i, err)
		}
		if i == numStages-1 && len(sample) > 0 && sh.outputs > 0 {
			if st.sampleHost == nil {
				st.sampleHost = make([]cudasample.SampleRowParams, serveOutputRows)
			}
			sh.sampled = layoutSample(st.sampleHost[:sh.outputs], sample)
			if sh.sampled {
				if err := st.dev.WithContext(st.ensureSampler); err != nil {
					return nil, fmt.Errorf("serve pp: stage %d sampler: %w", i, err)
				}
			}
		}
		shapes[i] = sh
		var exec *graph.Exec
		if err := st.dev.WithContext(func() error {
			var gerr error
			exec, gerr = st.graphFor(sh, st.eager)
			return gerr
		}); err != nil {
			return nil, fmt.Errorf("serve pp: stage %d graph: %w", i, err)
		}
		execs[i] = exec
	}

	// Phase 2: enqueue each stage asynchronously on its own stream with
	// event-ordered hidden-state hand-offs between adjacent stages.
	for i, st := range pp.stages {
		if i > 0 {
			if err := pp.handoffs[i-1].enqueue(n); err != nil {
				return nil, fmt.Errorf("serve pp: stage %d->%d: %w", i-1, i, err)
			}
		}
		sh := shapes[i]
		exec := execs[i]
		R := st.maxRows
		delay := pp.stageDelay[i]
		if err := st.dev.WithContext(func() error {
			if err := st.io.Slice(0, ioOut*R).CopyFromHostAsync(st.hostIO, st.stream); err != nil {
				return err
			}
			if sh.sampled {
				if err := st.sampler.params.Slice(0, sh.outputs).CopyFromHostAsync(st.sampleHost[:sh.outputs], st.stream); err != nil {
					return err
				}
			}
			if delay != nil {
				if err := delay.launch(st.stream); err != nil {
					return err
				}
			}
			if i < len(pp.waveppPools) && pp.waveppPools[i] != nil {
				if err := pp.waveppPools[i].flushRestoresAsync(st); err != nil {
					return err
				}
			}
			var launchErr error
			if exec != nil {
				launchErr = exec.Launch(st.stream)
			} else {
				st.runningStep = true
				launchErr = st.launch(sh)
				st.runningStep = false
			}
			if launchErr != nil {
				return launchErr
			}
			if i < len(pp.waveppPools) && pp.waveppPools[i] != nil {
				if err := pp.waveppPools[i].flushStoresAsync(st); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			pp.lastStepErr = err
			for _, pool := range pp.waveppPools {
				pool.abortPending()
			}
			return nil, fmt.Errorf("serve pp: stage %d launch: %w", i, err)
		}
	}

	// Phase 3: read output tokens from the last stage and synchronize its stream.
	last := pp.stages[numStages-1]
	lastSh := shapes[numStages-1]
	R := last.maxRows
	var out []int32
	if err := last.dev.WithContext(func() error {
		if lastSh.outputs > 0 {
			if err := last.io.Slice(ioOut*R, ioOut*R+lastSh.outputs).CopyToHostAsync(last.out[:lastSh.outputs], last.stream); err != nil {
				return err
			}
		}
		if err := last.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		out = append([]int32(nil), last.out[:len(outputs)]...)
		return nil
	}); err != nil {
		pp.lastStepErr = err
		return nil, fmt.Errorf("serve pp: stage %d sync: %w", numStages-1, err)
	}
	if err := pp.waveppNoteStepCompleted(rows); err != nil {
		pp.lastStepErr = err
		return nil, err
	}
	return out, nil
}
