package main

import (
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// A stepTracer brackets the prefill and the decode steps of the run it
// traces. Warmup steps never reach it ([runEngineSteps]), so a trace and
// its session span hold only the measured run.
type stepTracer interface {
	prefillBegin()
	prefillEnd(tokens int)
	// beginStep and endStep bracket decode step step, at position pos.
	beginStep(step int) error
	endStep(step, pos int) error
}

// traceSteps returns prefill and decode bracketed by t: the prefill of a
// prompt of n tokens from its first position to its last, and every
// decode step.
func traceSteps(t stepTracer, n int, prefill func(int32, int) (int32, error), decode func(int, int32, int) (int32, error)) (func(int32, int) (int32, error), func(int, int32, int) (int32, error)) {
	tracedPrefill := func(tok int32, pos int) (int32, error) {
		if pos == 0 {
			t.prefillBegin()
		}
		next, err := prefill(tok, pos)
		if pos == n-1 {
			t.prefillEnd(n)
		}
		return next, err
	}
	tracedDecode := func(step int, tok int32, pos int) (int32, error) {
		if err := t.beginStep(step); err != nil {
			return 0, err
		}
		next, err := decode(step, tok, pos)
		if err != nil {
			return 0, err
		}
		if err := t.endStep(step, pos); err != nil {
			return 0, err
		}
		return next, nil
	}
	return tracedPrefill, tracedDecode
}

// runEngineSteps runs -engine-step-times: one throwaway warmup request
// with prefill and decode as they are, then warmed with its token IDs,
// then the measured request with prefill and decode bracketed by t, if t
// is not nil, and returns the measured request's steps. Running the
// warmup untraced keeps its steps out of the trace and its time out of
// the session span.
func runEngineSteps(prompt []int32, steps, maxSeq int, reset, drain func() error, prefill func(int32, int) (int32, error), decode func(int, int32, int) (int32, error), t stepTracer, warmed func([]int32), emit func(int32) error, now func() time.Time) ([]engineStep, error) {
	ids, err := warmupEngineSteps(prompt, steps, maxSeq, reset, drain, prefill, decode, now)
	if err != nil {
		return nil, err
	}
	warmed(ids)
	if t != nil {
		prefill, decode = traceSteps(t, len(prompt), prefill, decode)
	}
	return generateEngineSteps(prompt, steps, maxSeq, drain, prefill, decode, emit, now)
}

// egraphIKETStepIO is the device boundary: begin resets and synchronizes
// IKET buffers; end drains their records. Sampling stays in the tracer.
type egraphIKETStepIO interface {
	iketBegin() error
	iketEnd(*ModelConfig, int, int) error
}

// egraphIKETTracer traces the decode steps selected by sample with IKET.
// An untraced step skips the IKET reset, synchronization and drain; its
// host time joins the gap of untraced steps the next traced step reports.
//
// With telemetry, a traced step that closes a telemetry step group
// carries the group's window on its step span.
type egraphIKETTracer struct {
	stepIO egraphIKETStepIO // nil uses eg

	eg     *egraphDecoder
	cfg    *ModelConfig
	sample cudaprof.TraceSample
	tele   *gpuTelemetry // nil without telemetry
}

func (t egraphIKETTracer) prefillBegin() {
	if t.tele != nil {
		t.tele.begin()
	}
	t.eg.ik.prefillBegin()
}

func (t egraphIKETTracer) prefillEnd(tokens int) { t.eg.ik.prefillEnd(tokens) }

func (t egraphIKETTracer) beginStep(step int) error {
	if t.tele != nil {
		t.tele.begin()
	}
	if !t.sample.Keep(step) {
		t.eg.ik.untracedBegin()
		return nil
	}
	return t.stepDriver().iketBegin()
}

func (t egraphIKETTracer) endStep(step, pos int) error {
	if !t.sample.Keep(step) {
		t.eg.ik.untracedEnd()
		if t.tele != nil {
			t.tele.step()
		}
		return nil
	}
	if err := t.stepDriver().iketEnd(t.cfg, step, pos); err != nil {
		return err
	}
	if t.tele != nil {
		t.tele.step()
		if attrs, ok := t.tele.window(); ok {
			t.eg.ik.annotateStep(step, attrs)
		}
	}
	return nil
}

func (t egraphIKETTracer) stepDriver() egraphIKETStepIO {
	if t.stepIO != nil {
		return t.stepIO
	}
	return t.eg
}
