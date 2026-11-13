//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudalane"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// serveGreen holds a serving backend's green contexts. The backend's step
// runs decode steps on the decode partition; prefill, a lane sharing that
// step's weights and KV cache, runs prefill steps on the prefill
// partition, one at a time, on worker's goroutine.
type serveGreen struct {
	parts   *cudagreen.Partitions
	prefill *serveStep
	// lane owns prefill's stream and resources; closing it closes prefill.
	lane   *cudalane.Lane
	worker serveGreenWorker
}

// openServeGreen splits dev's SMs as snapshot's serve.green_decode_sms
// asks, moves step onto the decode partition and builds the prefill lane
// on the other. It returns nil with the split off. On error it closes
// step, which may by then run on a partition.
func openServeGreen(dev *cuda.Device, tracker *cudamem.Tracker, step *serveStep, snapshot *servesettings.Snapshot) (_ *serveGreen, err error) {
	gr := &serveGreen{}
	defer func() {
		if err != nil {
			err = errors.Join(err, gr.close(step))
		}
	}()
	split, err := servesettings.ParseGreenSplit(snapshot.Scheduler.GreenDecodeSMs)
	if err != nil {
		return nil, err
	}
	if split.Off() {
		return nil, nil
	}
	if err := cudagreen.Supported(); err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	total, g, err := cudagreen.DeviceGranularity(dev.Raw())
	if err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = cudagreen.DefaultGranularity(arch); err != nil {
			return nil, fmt.Errorf("serve green: %w", err)
		}
	}
	g.IgnoreCoscheduling = snapshot.Scheduler.GreenIgnoreCoscheduling
	if g, err = cudagreen.DeviceSplit(dev.Raw(), g); err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	plan, err := serveGreenPlan(split, arch, total, g)
	if err != nil {
		return nil, err
	}
	if err := dev.WithContext(func() error {
		var err error
		gr.parts, err = cudagreen.Open(dev.Raw(), plan)
		return err
	}); err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	decode, err := dev.NewGreenStream(gr.parts.GreenCtx(serveGreenDecode))
	if err != nil {
		if decode != nil {
			err = errors.Join(err, decode.Close())
		}
		return nil, fmt.Errorf("serve green: decode stream: %w", err)
	}
	if err := step.rebindStream(decode); err != nil {
		return nil, fmt.Errorf("serve green: %w", err)
	}
	prefill, err := dev.NewGreenStream(gr.parts.GreenCtx(serveGreenPrefill))
	if err != nil {
		if prefill != nil {
			err = errors.Join(err, prefill.Close())
		}
		return nil, fmt.Errorf("serve green: prefill stream: %w", err)
	}
	if gr.prefill, gr.lane, err = step.newLane(prefill, tracker); err != nil {
		return nil, fmt.Errorf("serve green: prefill lane: %w", err)
	}
	log.Print(serveGreenSummary(plan))
	return gr, nil
}

// close waits for the worker and closes the prefill lane, step, whose
// stream may be in a green context, and then the green contexts.
func (gr *serveGreen) close(step *serveStep) error {
	gr.worker.wait()
	var err error
	if gr.lane != nil {
		err = gr.lane.Close()
	}
	err = errors.Join(err, step.close())
	gr.prefill, gr.lane = nil, nil
	if gr.parts != nil {
		err = errors.Join(err, gr.parts.Close())
		gr.parts = nil
	}
	return err
}

// closeServeStep closes step and, with gr set, the green contexts it runs
// in.
func closeServeStep(gr *serveGreen, step *serveStep) error {
	if gr == nil {
		return step.close()
	}
	return gr.close(step)
}

// rebindStream moves s onto st, closing its old stream. It must run before
// s captures a graph, since a graph's kernels keep the SMs of the stream
// they were captured on.
func (s *serveStep) rebindStream(st *cuda.Stream) error {
	if len(s.graphs) > 0 {
		return fmt.Errorf("serve step: rebind stream after capturing %d graphs", len(s.graphs))
	}
	old := s.stream
	s.stream = st
	err := s.dev.WithContext(func() error { return s.persistGateUp(s.dev) })
	if err := errors.Join(err, old.Close()); err != nil {
		return fmt.Errorf("serve step: rebind stream: %w", err)
	}
	return nil
}

// newLane returns a step on stream that shares s's serveShared state, the
// weights and KV cache among it, and has its own kernels, activations, host
// staging and matrix plans, so it can run beside s. Steps of the two must
// not write the same KV slot. The returned lane owns the step's stream,
// module and arena and everything the step builds; closing the lane closes
// the step. newLane takes ownership of stream. The step traces nothing and
// has no prefix cache. s must be a single-rank bfloat16 step.
func (s *serveStep) newLane(stream *cuda.Stream, tracker *cudamem.Tracker) (*serveStep, *cudalane.Lane, error) {
	if s.fp8 || s.tp != nil {
		return nil, nil, errors.Join(errors.New("serve lane: needs a single-rank bfloat16 step"), stream.Close())
	}
	l := s.laneStep()
	ln, err := cudalane.New(stream, tracker, func(ln *cudalane.Lane) error {
		l.stream, l.arena = ln.Stream(), ln.Arena()
		var err error
		if l.pdl {
			l.mod, err = loadServePDLKernels(l.dev)
		} else {
			l.mod, err = loadServeKernels(l.dev, true)
		}
		if err != nil {
			return err
		}
		ln.Defer(l.mod.Close)
		// The lane releases the stream, module and arena; the step's
		// close releases the rest, including what the step builds later,
		// such as graphs and its sampler, before the module.
		ln.Defer(func() error {
			l.stream, l.mod, l.arena = nil, nil, nil
			return l.close()
		})
		if err := cudalaunch.BindOwned(l.mod, &l.k); err != nil {
			return err
		}
		l.kernelNames = serveKernelNames(&l.k)
		if l.pdl {
			l.pdlKernels = servePDLSet(&l.k)
			l.pdlEdges = map[serveShape]int{}
			l.pdlChecked = map[serveShape]bool{}
		}
		l.attention = l.k.Attention8
		if s.attention == s.k.Attention4 {
			l.attention = l.k.Attention4
		}
		l.allocActivations(l.arena)
		if err := l.arena.Err(); err != nil {
			return fmt.Errorf("allocate: %w", err)
		}
		if err := l.dev.WithContext(func() error { return l.persistGateUp(l.dev) }); err != nil {
			return err
		}
		if err := l.allocHostIO(); err != nil {
			return err
		}
		return l.dev.WithContext(func() error { return l.buildPlans(l.runtimeSnapshot.Compiler.CUBLASLtAutotune) })
	})
	if err != nil {
		return nil, nil, fmt.Errorf("serve lane: %w", err)
	}
	return l, ln, nil
}

// laneStep returns the step newLane builds on: s's serveShared state and
// the settings a lane starts from, with no device resources.
func (s *serveStep) laneStep() *serveStep {
	return &serveStep{
		serveShared:     s.serveShared,
		dev:             s.dev,
		runtimeSnapshot: s.runtimeSnapshot,
		graphs:          map[serveCaptureKey]*cudagraph.Exec{},
		eager:           s.eager,
		tiled:           s.tiled,
		pageable:        s.pageable,
		pdl:             s.pdl,
	}
}

// startGreen sets up b's prefill worker.
func (b *serveBackend) startGreen() {
	b.green.worker.pending = func() bool {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(b.pending) > 0 && !b.closed
	}
	b.green.worker.step = b.runGreenPrefill
}

// runGreenPrefill runs one prefill-only step of pending prompt rows on the
// prefill lane, beside any decode step on the backend's step. The host
// waits for the step's output tokens before it reports a finished prompt,
// and a prompt's sequence joins decode steps only once reported, so its KV
// rows are complete before a decode step reads them: the slot handoff needs
// no device event.
func (b *serveBackend) runGreenPrefill() {
	lane := b.green.prefill
	snapshot := lane.runtimeSnapshot
	if b.settings != nil {
		snapshot = b.settings.Snapshot()
	}
	lane.runtimeSnapshot = snapshot
	lane.eager = snapshot.Prefill.Eager
	limit, _ := servePromptRowLimit(snapshot, 0)
	stepID := b.stepIDs.Add(1)

	type part struct {
		p    *servePrompt
		last bool
	}
	var (
		rows     []serveRow
		outputs  []int
		parts    []part
		finished []*continuousbatch.State
	)
	wave := continuousbatch.Wave{ID: b.waveSeq.Add(1), Phase: "prefill", StartedAt: time.Now()}
	b.mu.Lock()
	canceled := b.takeCanceledLocked()
	for _, p := range b.pending {
		room := limit - len(rows)
		if room == 0 || len(outputs) == serveOutputRows {
			break
		}
		if !p.prefixChecked {
			p.prefixChecked = true
			p.prepareGen = snapshot.Generation
			p.slotMatched = 0
			b.slotKV.invalidateSlot(p.seq.slot)
			p.admissionStepID = stepID
		}
		k := min(room, len(p.tokens)-p.next)
		for j := range k {
			rows = append(rows, serveRow{token: p.tokens[p.next+j], slot: p.seq.slot, pos: p.next + j, seq: p.seq.gen})
		}
		p.next += k
		last := p.next == len(p.tokens)
		if last {
			outputs = append(outputs, len(rows)-1)
			p.firstTokenStepID = stepID
			finished = append(finished, p.state)
		}
		if p.state != nil && p.state.ID != "" {
			wave.RequestIDs = append(wave.RequestIDs, p.state.ID)
		}
		parts = append(parts, part{p: p, last: last})
	}
	b.mu.Unlock()
	b.finishCanceled(canceled, snapshot)
	if len(rows) == 0 {
		return
	}
	ctx := continuousbatch.WithWave(context.Background(), wave)
	lane.traceStepID = stepID
	lane.tracePhase = "prefill"
	var next []int32
	var err error
	if sample := stepSamplers(nil, finished); sample != nil {
		next, err = lane.runSampled(ctx, rows, outputs, sample, nil)
	} else {
		next, err = lane.run(ctx, rows, outputs)
	}
	b.mu.Lock()
	j := 0
	var done []*servePrompt
	for _, pt := range parts {
		switch {
		case err != nil:
			b.slotKV.invalidateSlot(pt.p.seq.slot)
		case pt.last:
			pt.p.first = next[j]
			j++
		default:
			continue
		}
		done = append(done, pt.p)
	}
	// Finished prompts lead the queue, in the order they were taken.
	b.pending = b.pending[len(done):]
	b.mu.Unlock()
	for _, p := range done {
		b.finishPrompt(p, snapshot, err)
	}
}
