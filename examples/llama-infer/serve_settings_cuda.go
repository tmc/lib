//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

// serveGraphWarmStats reports actual preparation work. DeviceBytesDelta is the
// staging-time change in context free memory before retiring old graphs, not
// an allocator attribution to graph nodes.
type serveGraphWarmStats struct {
	GraphCount       int     `json:"graph_count"`
	DurationMS       float64 `json:"duration_ms"`
	DeviceBytesDelta *int64  `json:"device_bytes_delta,omitempty"`
}

func (b *serveBackend) setSettings(m *servesettings.Manager) error {
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	if b.settings != nil {
		return fmt.Errorf("serving settings already attached")
	}
	next := m.Snapshot()
	if next.Admission.MaxActive > len(b.gen) {
		return fmt.Errorf("serve.max_active exceeds physical KV capacity %d", len(b.gen))
	}
	if err := validateSamplingSettings(next); err != nil {
		return err
	}
	if err := b.step.validateTracingSettings(next); err != nil {
		return err
	}
	if err := b.step.tp.validateSettings(next); err != nil {
		return err
	}
	tracing, err := effectiveServeTracingSettings(next)
	if err != nil {
		return err
	}
	prepared, err := b.step.prepareStepLog(tracing.StepLogPath)

	if err != nil {
		return err
	}
	defer prepared.close()
	if err := b.warmSettings(context.Background(), next); err != nil {
		return err
	}
	b.step.commitStepLog(prepared)
	b.step.hostTiming = next.Tracing.HostTiming
	b.step.tp.syncSettings(next)
	b.syncDetok = next.Prefill.SyncDetokenize
	b.settings = m
	b.step.managed = true
	m.SetTransition(b.transitionSettings)
	return nil
}

// transitionSettings validates and stages host files before acquiring the step
// boundary, then commits the backend transition under stepMu. Because serveStep
// owns a single device arena and CUDA stream, opt-in live graph pre-capture
// (serve.pre_capture_graphs=true) runs under stepMu and records the measured
// step-path stall in warmStats.DurationMS and Snapshot.WarmDurationMS. With the
// default serve.pre_capture_graphs=false, warmSettings captures no bf16 graphs
// on the transition path and re-captures only the 9 fp8 decode shapes; other
// missing shapes are captured on first use.
func (b *serveBackend) transitionSettings(ctx context.Context, prev, next *servesettings.Snapshot, activate func()) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if next.Admission.MaxActive > len(b.gen) {
		return fmt.Errorf("serve.max_active exceeds physical KV capacity %d", len(b.gen))
	}
	if err := validateSamplingSettings(next); err != nil {
		return err
	}
	if prev.Prefill.SyncDetokenize != next.Prefill.SyncDetokenize {
		return fmt.Errorf("serve.sync_detokenize requires restart: scheduler worker selection")
	}
	if prev.Prefill.PageableIO != next.Prefill.PageableIO {
		return fmt.Errorf("serve.pageable_io requires restart: changes host staging allocation")
	}
	nextTrace, err := effectiveServeTracingSettings(next)
	if err != nil {
		return err
	}
	prevTrace, err := effectiveServeTracingSettings(prev)
	if err != nil {
		return err
	}
	for _, path := range []string{nextTrace.IKETOTLPOut, nextTrace.IKETPerfettoOut} {
		if path == "" {
			continue
		}
		f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
		if err != nil {
			return fmt.Errorf("prepare tracing output: %w", err)
		}
		if err = f.Close(); err != nil {
			return fmt.Errorf("prepare tracing output: %w", err)
		}
	}
	var openedLogger *serveStepLogger
	if prevTrace.StepLogPath != nextTrace.StepLogPath && nextTrace.StepLogPath != "" {
		var err error
		openedLogger, err = newServeStepLogger(nextTrace.StepLogPath)
		if err != nil {
			return err
		}
		defer func() {
			if openedLogger != nil {
				_ = openedLogger.close()
			}
		}()
	}
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		return fmt.Errorf("serving backend closed")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := b.step.validateTracingSettings(next); err != nil {
		return err
	}
	if err := b.step.tp.validateSettings(next); err != nil {
		return err
	}
	var prepared *serveStepLogPreparation
	if prevTrace.StepLogPath != nextTrace.StepLogPath {
		prepared, err = b.step.prepareStepLogWithLogger(openedLogger)
		if err != nil {
			return err
		}
		openedLogger = nil
		defer prepared.close()
	}
	needsWarm := serveGraphSettingsChanged(prev, next)
	if needsWarm {
		if err = b.warmSettings(ctx, next); err != nil {
			return err
		}
	} else {
		if err = ctx.Err(); err != nil {
			return err
		}
		if err = b.step.applyTracingSettings(next); err != nil {
			return err
		}
		b.step.runtimeSnapshot = next
	}
	// Nothing below this point can fail: successful preparation must publish.
	if prepared != nil {
		b.step.commitStepLog(prepared)
	}
	b.resetSlotKV()
	b.step.hostTiming = next.Tracing.HostTiming
	b.step.tp.syncSettings(next)
	activate()
	return nil
}

// warmSettings updates step kernel flags and, when serve.pre_capture_graphs is
// enabled, pre-captures warm shapes. With default settings (pre_capture_graphs
// false), the initial attach keeps the 9 fp8 decode graphs built at startup and
// captures nothing new, a live transition re-captures only those 9 fp8 shapes,
// and other missing shapes are captured on first use via s.graph(sh).
func (b *serveBackend) warmSettings(ctx context.Context, next *servesettings.Snapshot) error {
	s := b.step
	if next.Prefill.BurstPrefillTokens > s.maxRows || next.Prefill.ChunkRows > s.maxRows {
		return fmt.Errorf("prefill budget exceeds allocated capacity %d", s.maxRows)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	prev := s.runtimeSnapshot
	oldGraphs, oldTiled, oldEager := s.graphs, s.tiled, s.eager
	group := s.cfg.NumAttentionHeads / s.cfg.NumKeyValueHeads
	s.tiled = s.cfg.HeadDim() == 64 && group*servePrefillTile == 64 && !next.Prefill.UntiledAttention
	s.eager = next.Prefill.Eager || s.tp != nil
	var shapes []serveShape
	var preserveExisting bool
	if s.tp == nil {
		shapes, preserveExisting = plannedWarmShapes(next, s.fp8, s.tiled, s.slots, !s.managed && s.tiled == oldTiled && s.eager == oldEager)
	} else {
		preserveExisting = true
	}
	if preserveExisting {
		oldGraphs = nil
	} else {
		s.graphs = make(map[serveCaptureKey]*cudagraph.Exec)
	}
	started := time.Now()
	var before, after uint
	var measured bool
	s.runtimeSnapshot = next
	err := b.desc.checkStep(s)
	if err == nil {
		err = s.applyTracingSettings(next)
	}
	if err == nil && len(shapes) > 0 {
		err = s.dev.WithContext(func() error {
			var infoErr error
			before, _, infoErr = driver.MemGetInfo()
			measured = infoErr == nil
			for _, sh := range shapes {
				if err := ctx.Err(); err != nil {
					return err
				}
				if _, captureErr := s.graph(sh); captureErr != nil {
					return captureErr
				}
			}
			if measured {
				after, _, infoErr = driver.MemGetInfo()
				measured = infoErr == nil
			}
			return nil
		})
	}
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		if !preserveExisting {
			for _, g := range s.graphs {
				_ = g.Destroy()
			}
			s.graphs = oldGraphs
		}
		s.tiled, s.eager = oldTiled, oldEager
		s.runtimeSnapshot = prev
		if prev != nil {
			_ = s.applyTracingSettings(prev)
		}
		return fmt.Errorf("warm serving graphs: %w", err)
	}
	stats := serveGraphWarmStats{GraphCount: len(s.graphs), DurationMS: float64(time.Since(started)) / float64(time.Millisecond)}
	if measured {
		delta := int64(before) - int64(after)
		stats.DeviceBytesDelta = &delta
	}
	for _, g := range oldGraphs {
		_ = g.Destroy()
	}
	b.resetSlotKV()
	s.warmStats = stats
	if stats.DeviceBytesDelta != nil {
		log.Printf("serve graph warmup: graphs=%d duration_ms=%.3f device_bytes_delta=%d", stats.GraphCount, stats.DurationMS, *stats.DeviceBytesDelta)
	} else {
		log.Printf("serve graph warmup: graphs=%d duration_ms=%.3f device_bytes_delta=unavailable", stats.GraphCount, stats.DurationMS)
	}
	return nil
}

// A log replacement is staged without closing the active logger. Failed graph
// preparation therefore leaves the last-good logger usable.
type serveStepLogPreparation struct {
	logger     *serveStepLogger
	start, end *cuda.Event
	newEvents  bool
	committed  bool
}

func (s *serveStep) prepareStepLog(path string) (*serveStepLogPreparation, error) {
	l, err := newServeStepLogger(path)
	if err != nil {
		return nil, err
	}
	return s.prepareStepLogWithLogger(l)
}

func (s *serveStep) prepareStepLogWithLogger(l *serveStepLogger) (*serveStepLogPreparation, error) {
	p := &serveStepLogPreparation{logger: l, start: s.evStart, end: s.evEnd}
	if l == nil {
		return p, nil
	}
	if p.start != nil && p.end != nil {
		return p, nil
	}
	err := s.dev.WithContext(func() error {
		var err error
		p.start, err = s.dev.NewEvent()
		if err != nil {
			return err
		}
		p.end, err = s.dev.NewEvent()
		if err != nil {
			_ = p.start.Close()
			p.start = nil
		}
		return err
	})
	if err != nil {
		_ = l.close()
		return nil, fmt.Errorf("prepare step log events: %w", err)
	}
	p.newEvents = true
	return p, nil
}
func (p *serveStepLogPreparation) close() {
	if p.committed {
		return
	}
	if p.logger != nil {
		_ = p.logger.close()
	}
	if p.newEvents {
		_ = p.start.Close()
		_ = p.end.Close()
	}
}
func (s *serveStep) commitStepLog(p *serveStepLogPreparation) {
	old := s.stepLog
	s.stepLog = p.logger
	s.evStart, s.evEnd = p.start, p.end
	p.committed = true
	if old != nil {
		_ = old.close()
	}
}

type serveSettingsStepKey struct{}
type serveSettingsStep struct {
	backend  *serveBackend
	snapshot *servesettings.Snapshot
}

func (b *serveBackend) WithSettingsStep(ctx context.Context, run func(context.Context, *servesettings.Snapshot)) {
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	var snap *servesettings.Snapshot
	if b.settings != nil {
		snap = b.settings.Snapshot()
	} else {
		snap = b.step.runtimeSnapshot
	}
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		var cancel context.CancelFunc
		ctx, cancel = context.WithCancel(ctx)
		cancel()
	}
	run(context.WithValue(ctx, serveSettingsStepKey{}, serveSettingsStep{b, snap}), snap)
}
func (b *serveBackend) stepSnapshot(ctx context.Context) *servesettings.Snapshot {
	if step, ok := ctx.Value(serveSettingsStepKey{}).(serveSettingsStep); ok && step.backend == b {
		return step.snapshot
	}
	if b.settings != nil {
		return b.settings.Snapshot()
	}
	return b.step.runtimeSnapshot
}
