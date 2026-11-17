//go:build !tpu

package main

import (
	"fmt"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// serveTracing is derived from one immutable settings snapshot.
type serveTracing struct {
	Mode      cudaprof.TraceMode
	ModeSet   bool
	Sample    cudaprof.TraceSample
	Tracing   servesettings.Tracing
	Export    IKETTraceOptions
	Telemetry bool
}

func serveTracingFromSettings(snapshot *servesettings.Snapshot) (serveTracing, error) {
	if snapshot == nil {
		return serveTracing{}, fmt.Errorf("trace settings snapshot is nil")
	}
	t, err := snapshot.Tracing.Resolve()
	if err != nil {
		return serveTracing{}, err
	}
	sample, err := cudaprof.ParseTraceSample(t.Sample)
	if err != nil {
		return serveTracing{}, err
	}
	result := serveTracing{ModeSet: t.Mode != "", Sample: sample, Tracing: t, Telemetry: t.Telemetry}
	if result.ModeSet {
		result.Mode, err = cudaprof.ParseTraceMode(t.Mode)
		if err != nil {
			return serveTracing{}, err
		}
	} else if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled {
		result.Mode = cudaprof.TraceModeIKETStage
	} else if t.StepLogPath != "" {
		result.Mode = cudaprof.TraceModeStep
	} else if t.Telemetry {
		result.Mode = cudaprof.TraceModeTelemetry
	}
	opts, err := traceOptionsFromSettings(snapshot)
	if err != nil {
		return serveTracing{}, err
	}
	result.Export = opts
	if !result.ModeSet && (t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled) {
		switch opts.Level {
		case IKETLevelStep, IKETLevelLayer, IKETLevelKernel:
			result.Mode = cudaprof.TraceModeIKETKernel
		case IKETLevelAllWarps, IKETLevelFull:
			result.Mode = cudaprof.TraceModeIKETWarps
		}
	}
	return result, nil
}
