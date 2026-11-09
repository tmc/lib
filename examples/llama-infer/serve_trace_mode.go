//go:build !tpu

package main

import (
	"fmt"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// serveTracing is derived from one immutable settings snapshot.
type serveTracing struct {
	Mode      cudaotlp.TraceMode
	ModeSet   bool
	Sample    cudaotlp.TraceSample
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
	sample, err := cudaotlp.ParseTraceSample(t.Sample)
	if err != nil {
		return serveTracing{}, err
	}
	result := serveTracing{ModeSet: t.Mode != "", Sample: sample, Tracing: t, Telemetry: t.Telemetry}
	if result.ModeSet {
		result.Mode, err = cudaotlp.ParseTraceMode(t.Mode)
		if err != nil {
			return serveTracing{}, err
		}
	} else if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled {
		result.Mode = cudaotlp.TraceModeIKETStage
	} else if t.StepLogPath != "" {
		result.Mode = cudaotlp.TraceModeStep
	} else if t.Telemetry {
		result.Mode = cudaotlp.TraceModeTelemetry
	}
	opts, err := traceOptionsFromSettings(snapshot)
	if err != nil {
		return serveTracing{}, err
	}
	result.Export = opts
	if !result.ModeSet && (t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled) {
		switch opts.Level {
		case IKETLevelStep, IKETLevelLayer, IKETLevelKernel:
			result.Mode = cudaotlp.TraceModeIKETKernel
		case IKETLevelAllWarps, IKETLevelFull:
			result.Mode = cudaotlp.TraceModeIKETWarps
		}
	}
	return result, nil
}
