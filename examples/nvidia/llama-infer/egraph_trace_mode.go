package main

import (
	"errors"
	"flag"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// Tracing is chosen with -trace-mode, -trace-sample and -trace-out, the
// flags of the hand-written serve path (examples/llama-infer), with the
// same contradiction rules. A mode maps onto this command's own switches:
//
//	-trace-mode=       mechanism
//	off                no IKET code in the generated kernels; no step timer
//	telemetry          as off, plus GPU telemetry (-telemetry)
//	step               the step timer (-step-times); -trace-out writes its
//	                   Perfetto timeline (-trace)
//	host               nothing in process: run cudatracehost against this command
//	kernel-timestamps  nothing in process: run this command under
//	                   cudaprof capture --capture-range -o x.pprof -- llama-infer ...
//	iket-kernel        -egraph-iket: one IKET range per CTA of every generated
//	                   decode kernel, written to -trace-out
//	iket-stage         iket-kernel plus a span per megakernel stage; needs
//	                   -egraph-mega
//	iket-warps         refused: this path exports no per-warp spans
//
// The e-graph path has no sub-stages. Its only ranges below a kernel are
// a megakernel's stages, which iket-stage exports. Under iket-kernel a
// megakernel is still timed by its stage ranges, its only probes, and
// exports only its kernel span, so iket-kernel costs the same on the
// device either way and matches the hand-written path's iket-kernel
// density of one span per kernel. Without -egraph-mega there are no
// stages, so iket-stage is refused rather than taken to mean iket-kernel.
//
// -trace-sample=every:N traces decode steps 0, N, 2N, ...: an untraced
// step skips the IKET reset, synchronization and drain, though its
// kernels' probes still run into the unreset buffers, which drop events
// once full. Its time becomes a host span, llama_infer.host.untraced_steps,
// so the session stays covered. request and tail are refused: this
// command serves no requests, and tail needs the lane 50 flight recorder.
//
// Every mode but off turns on GPU telemetry, and -telemetry adds it to
// any mode, off included: an nvtelemetry.Monitor, opened by the device's
// PCI bus ID, samples the SM clock, temperature and clocks-event reasons
// every 20 ms on its own goroutine. The measured run's window goes on a
// GPU_TELEMETRY line and the IKET session span, and each group of decode
// steps long enough to hold samples on the step span that closes it, with
// gpu.telemetry.steps. Without NVML, as on macOS, the line and the session
// span say gpu.telemetry.unavailable, and the run goes on.
//
// The old switches stay as overrides. -step-times and -trace add the step
// timer to any mode but off, and -egraph-iket under an IKET mode must
// name the -trace-out file if both are set. Any other combination is
// refused: -egraph-iket under a mode without IKET, a -trace-sample other
// than all under one, and two paths for one output. With no -trace-mode,
// the old switches alone decide, as before.
var (
	traceModeFlag   traceModeValue
	traceSampleFlag cudaprof.TraceSample
	traceOutFlag    = flag.String("trace-out", "", "output of -trace-mode: the Perfetto timeline for step, OTLP JSONL for the iket modes")
)

func init() {
	flag.Var(&traceModeFlag, "trace-mode", "trace mode, cheapest first: off, telemetry, step, host, kernel-timestamps, iket-kernel or iket-stage (default: -egraph-iket, -step-times and -trace decide)")
	flag.Var(&traceSampleFlag, "trace-sample", "decode steps an IKET trace mode traces: all or every:N")
}

// traceModeValue is a [cudaotlp.TraceMode] flag that remembers whether it
// was set, so that no -trace-mode leaves the old switches in charge.
type traceModeValue struct {
	mode cudaprof.TraceMode
	set  bool
}

func (v *traceModeValue) String() string {
	if v == nil || !v.set {
		return ""
	}
	return v.mode.String()
}

// Set sets the mode from s. An empty s, the flag's default, unsets it.
func (v *traceModeValue) Set(s string) error {
	if s == "" {
		*v = traceModeValue{}
		return nil
	}
	if err := v.mode.Set(s); err != nil {
		return err
	}
	v.set = true
	return nil
}

// tracing is the run's tracing, which run resolves from the flags before
// anything else.
var tracing egraphTracing

// egraphTraceInputs holds the switches tracing is resolved from.
type egraphTraceInputs struct {
	Mode       cudaprof.TraceMode
	ModeSet    bool
	Sample     cudaprof.TraceSample
	TraceOut   string // -trace-out
	EgraphIKET string // -egraph-iket
	Trace      string // -trace
	StepTimes  bool   // -step-times
	Mega       bool   // -egraph-mega
	Telemetry  bool   // -telemetry
}

// egraphTracing is the resolved tracing configuration.
type egraphTracing struct {
	// Mode is the -trace-mode value, or the mode the old switches amount
	// to; ModeSet reports that it came from -trace-mode.
	Mode    cudaprof.TraceMode
	ModeSet bool
	Sample  cudaprof.TraceSample
	// IKETOut is the -egraph-iket output; empty means no IKET code.
	IKETOut string
	// Stages exports megakernel stage spans.
	Stages    bool
	Trace     string // -trace
	StepTimes bool   // -step-times
	// Telemetry samples the GPU through NVML: every mode but off, or
	// -telemetry, which adds it to any mode.
	Telemetry bool
}

// egraphFlagTraceInputs returns the tracing switches from the flags.
func egraphFlagTraceInputs() egraphTraceInputs {
	return egraphTraceInputs{
		Mode:       traceModeFlag.mode,
		ModeSet:    traceModeFlag.set,
		Sample:     traceSampleFlag,
		TraceOut:   *traceOutFlag,
		EgraphIKET: *egraphIKETFlag,
		Trace:      *tracePath,
		StepTimes:  *stepTimesFlag,
		Mega:       *egraphMegaFlag,
		Telemetry:  *telemetryFlag,
	}
}

// resolveEgraphTracing resolves tracing from in, refusing contradictory
// switches. See the comment on traceModeFlag.
func resolveEgraphTracing(in egraphTraceInputs) (egraphTracing, error) {
	traceOut := strings.TrimSpace(in.TraceOut)
	iketOut := strings.TrimSpace(in.EgraphIKET)
	trace := strings.TrimSpace(in.Trace)

	switch in.Sample.Kind {
	case cudaprof.SampleRequest:
		return egraphTracing{}, errors.New("-trace-sample=request needs requests to trace; this command serves none (use the hand-written serve path, examples/llama-infer)")
	case cudaprof.SampleTail:
		return egraphTracing{}, errors.New("-trace-sample=tail needs the lane 50 flight recorder, which is not on this branch")
	}

	if !in.ModeSet {
		if traceOut != "" {
			return egraphTracing{}, errors.New("-trace-out needs a -trace-mode")
		}
		t := egraphTracing{Sample: in.Sample, IKETOut: iketOut, Stages: in.Mega, Trace: trace, StepTimes: in.StepTimes, Telemetry: in.Telemetry}
		switch {
		case iketOut != "" && in.Mega:
			t.Mode = cudaprof.TraceModeIKETStage
		case iketOut != "":
			t.Mode = cudaprof.TraceModeIKETKernel
		case trace != "" || in.StepTimes:
			t.Mode = cudaprof.TraceModeStep
		}
		if in.Sample.Kind != cudaprof.SampleAll && iketOut == "" {
			return egraphTracing{}, fmt.Errorf("-trace-sample=%s needs IKET tracing (-egraph-iket)", in.Sample)
		}
		return t, nil
	}

	mode := in.Mode
	t := egraphTracing{Mode: mode, ModeSet: true, Sample: in.Sample, Trace: trace, StepTimes: in.StepTimes, Telemetry: mode.Telemetry() || in.Telemetry}
	if mode == cudaprof.TraceModeOff && (trace != "" || in.StepTimes) {
		return egraphTracing{}, errors.New("-trace-mode=off contradicts -trace and -step-times")
	}
	if !mode.IKET() {
		if iketOut != "" {
			return egraphTracing{}, fmt.Errorf("-trace-mode=%s compiles IKET out, but -egraph-iket asks for IKET", mode)
		}
		if in.Sample.Kind != cudaprof.SampleAll {
			return egraphTracing{}, fmt.Errorf("-trace-sample=%s needs an IKET -trace-mode, not %s", in.Sample, mode)
		}
		if mode == cudaprof.TraceModeStep {
			if traceOut != "" && trace != "" && traceOut != trace {
				return egraphTracing{}, fmt.Errorf("-trace-out %s and -trace %s name two timelines", traceOut, trace)
			}
			t.StepTimes = true
			if traceOut != "" {
				t.Trace = traceOut
			}
			return t, nil
		}
		if traceOut != "" {
			return egraphTracing{}, fmt.Errorf("-trace-mode=%s writes nothing in process, so -trace-out has nothing to write", mode)
		}
		return t, nil
	}

	switch mode {
	case cudaprof.TraceModeIKETWarps:
		return egraphTracing{}, errors.New("-trace-mode=iket-warps is not supported on the e-graph path, which exports no per-warp spans (use iket-stage with -egraph-mega)")
	case cudaprof.TraceModeIKETStage:
		if !in.Mega {
			return egraphTracing{}, errors.New("-trace-mode=iket-stage needs -egraph-mega: only a megakernel has stages on the e-graph path (use iket-kernel)")
		}
	}
	if traceOut != "" && iketOut != "" && traceOut != iketOut {
		return egraphTracing{}, fmt.Errorf("-trace-out %s and -egraph-iket %s name two OTLP outputs", traceOut, iketOut)
	}
	t.IKETOut = iketOut
	if traceOut != "" {
		t.IKETOut = traceOut
	}
	if t.IKETOut == "" {
		return egraphTracing{}, fmt.Errorf("-trace-mode=%s needs an output: set -trace-out", mode)
	}
	t.Stages = mode == cudaprof.TraceModeIKETStage
	return t, nil
}

// apply sets the switches t maps onto.
func (t egraphTracing) apply() {
	*egraphIKETFlag = t.IKETOut
	*tracePath = t.Trace
	*stepTimesFlag = t.StepTimes
}

// traceLevel returns the trace.level t exports: stage with megakernel
// stage spans, kernel otherwise.
func (t egraphTracing) traceLevel() string {
	if t.Stages {
		return "stage"
	}
	return "kernel"
}

// describe returns a one-line summary of t.
func (t egraphTracing) describe() string {
	var b strings.Builder
	fmt.Fprintf(&b, "trace.mode=%s trace.sample=%s", t.Mode, t.Sample)
	if t.IKETOut != "" {
		fmt.Fprintf(&b, " otlp=%s trace.level=%s", t.IKETOut, t.traceLevel())
	}
	if t.Trace != "" {
		fmt.Fprintf(&b, " perfetto=%s", t.Trace)
	}
	if t.Telemetry {
		b.WriteString(" telemetry")
	}
	switch t.Mode {
	case cudaprof.TraceModeKernelTimestamps:
		b.WriteString(" (kernel timestamps come from an external capture: cudaprof capture --capture-range -o x.pprof -- llama-infer ...)")
	case cudaprof.TraceModeHost:
		b.WriteString(" (host intervals come from an external probe: cudatracehost -pid <pid> -library <libcuda.so.1>)")
	}
	return b.String()
}
