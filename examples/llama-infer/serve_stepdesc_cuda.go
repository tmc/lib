//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// runDescriptor runs the step d describes and returns the next token of
// each of its output rows, in order. Every per-step setting comes from d:
// the executor reads neither the environment nor the profiler's state, and
// it checks that d's graph key matches the rows' launch geometry.
func (s *serveStep) runDescriptor(ctx context.Context, d *stepdesc.Descriptor) ([]int32, error) {
	// In-kernel tracing is compiled into the step's kernels and captured
	// graphs, and its export reads flags and the environment each step,
	// so a descriptor-driven executor is built without it, and without
	// request tracing. Every s.iket != nil and s.reqTrace != nil branch is
	// then dead, which TestDescriptorStepBoundary relies on.
	if s.iket != nil {
		return nil, fmt.Errorf("serve step: %w", errDescIKET)
	}
	if s.reqTrace != nil {
		return nil, fmt.Errorf("serve step: %w", errDescRequestTrace)
	}
	if d.Abort != 0 {
		return nil, fmt.Errorf("serve step %d: aborted with cause %d", d.StepID, d.Abort)
	}
	if d.Flags&stepdesc.Trace != 0 {
		return nil, fmt.Errorf("serve step %d: descriptor asks for in-kernel tracing", d.StepID)
	}
	if len(d.Rows) == 0 {
		return nil, errors.New("serve step: descriptor has no rows")
	}
	rows := make([]serveRow, len(d.Rows))
	for i, r := range d.Rows {
		rows[i] = serveRow{token: r.Token, slot: int(r.Slot), pos: int(r.Pos)}
	}
	outputs := make([]int, len(d.Outputs))
	for i, o := range d.Outputs {
		outputs[i] = int(o)
	}
	return s.runWith(ctx, rows, outputs, nil, nil, serveStepControlOf(d))
}

// Errors for tracing that descriptor-driven steps cannot run with.
var (
	errDescIKET         = errors.New("-serve-descriptors cannot run with in-kernel tracing, which -serve-iket, -serve-iket-otlp-out or -serve-iket-perfetto-out (trace.iket_enabled, trace.iket_otlp_out, trace.iket_perfetto_out) turns on: unset them or drop -serve-descriptors")
	errDescRequestTrace = errors.New("-serve-descriptors cannot run with request tracing, which -trace-requests turns on: drop one of the two flags")
)

// descTracing returns an error naming the tracing s was built with that
// descriptor-driven steps cannot run with, or nil if there is none.
func (s *serveStep) descTracing() error {
	switch {
	case s.iket != nil:
		return errDescIKET
	case s.reqTrace != nil:
		return errDescRequestTrace
	}
	return nil
}

// serveDescRows returns rows as descriptor rows. Each row's Seq is the
// sequence generation captured when the row was packed, so a slot released
// or reused while the step waits does not change whom the row is blamed on.
func serveDescRows(rows []serveRow) []stepdesc.Row {
	d := make([]stepdesc.Row, len(rows))
	for i, r := range rows {
		d[i] = stepdesc.Row{Token: r.token, Pos: int32(r.pos), Slot: int32(r.slot), Seq: uint32(r.seq)}
	}
	return d
}

// checkStep reports whether s still runs the steps p plans: a settings
// change that switches s between eager and graph launches, or between
// tiled and untiled attention, is refused while descriptors are on, as the
// descriptor log's preamble and graph keys assume the settings it started
// with. A nil p accepts any settings.
func (p *serveDescPlanner) checkStep(s *serveStep) error {
	if p == nil || s.eager == p.eager && s.tiled == p.tiled {
		return nil
	}
	return fmt.Errorf("serve descriptors: serve.eager and serve.untiled_prefill_attn cannot change while -serve-descriptors is on (eager %v to %v, tiled attention %v to %v): restart with the new settings", p.eager, s.eager, p.tiled, s.tiled)
}

// checkShape reports whether sh, the geometry the executor laid the rows
// out in, is the one the descriptor's graph key names.
func (c *serveStepControl) checkShape(sh serveShape) error {
	if k := serveGraphKey(sh.rows, sh.outputs, sh.singles, sh.tiles); k != c.graphKey {
		return fmt.Errorf("serve step: graph key %#x, rows lay out as %#x", c.graphKey, k)
	}
	return nil
}

// descSettings returns the settings snapshot of s.
func (s *serveStep) descSettings() serveDescSettings {
	return serveDescSettings{
		Slots: s.slots, MaxRows: s.maxRows, PrefillRows: s.prefillRows,
		Eager: s.eager, Tiled: s.tiled, FP8: s.fp8, Trace: s.iket != nil,
		MaxSeqLen: s.cfg.MaxSeqLen,
	}
}
