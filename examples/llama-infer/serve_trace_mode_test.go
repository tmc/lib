//go:build !tpu

package main

import (
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"testing"
	"time"
)

func TestServeTracingFromSettings(t *testing.T) {
	for _, tc := range []struct {
		name, mode, sample, level string
		request                   bool
		telemetry                 bool
	}{
		{name: "default", level: IKETLevelExemplar},
		{name: "off", mode: "off", level: IKETLevelExemplar},
		{name: "telemetry", mode: "telemetry", level: IKETLevelExemplar, telemetry: true},
		{name: "kernel", mode: "iket-kernel", level: IKETLevelKernel, telemetry: true},
		{name: "stage", mode: "iket-stage", level: IKETLevelExemplar, telemetry: true},
		{name: "warps", mode: "iket-warps", level: IKETLevelAllWarps, telemetry: true},
		{name: "every", mode: "iket-stage", sample: "every:4", level: IKETLevelExemplar, telemetry: true},
		{name: "request", mode: "iket-kernel", sample: "request", level: IKETLevelKernel, request: true, telemetry: true},
		{name: "tail", mode: "iket-stage", sample: "tail:12ms", level: IKETLevelExemplar, telemetry: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values := map[string]any{"trace.mode": tc.mode, "trace.sample": tc.sample}
			if tc.mode == "iket-kernel" || tc.mode == "iket-stage" || tc.mode == "iket-warps" {
				if tc.sample == "tail:12ms" {
					values["trace.flight_dir"] = "flights"
				} else {
					values["trace.out"] = "trace"
				}
			}
			m, err := servesettings.New(servesettings.Options{Bootstrap: values})
			if err != nil {
				t.Fatal(err)
			}
			before := m.Snapshot().Tracing
			got, err := serveTracingFromSettings(m.Snapshot())
			if err != nil {
				t.Fatal(err)
			}
			if got.Export.Level != tc.level || got.Telemetry != tc.telemetry || got.Tracing.RequestsEnabled != tc.request || m.Snapshot().Tracing != before {
				t.Fatalf("mode resolution: %+v", got)
			}
			if tc.level == IKETLevelKernel && got.Export.SubStages {
				t.Fatal("kernel mode retained substages")
			}
			if tc.request && got.Tracing.RequestsDir != "trace" {
				t.Fatal("request output not mapped", got.Tracing.RequestsDir)
			}
			if tc.sample == "every:4" && (got.Sample.Kind != cudaprof.SampleEvery || got.Sample.N != 4) {
				t.Fatal(got.Sample)
			}
			if got.Sample.Kind == cudaprof.SampleTail {
				opts, err := flightOptionsFromSettings(m.Snapshot(), serveFlightOptions{})
				if err != nil || opts.StepThreshold != 12*time.Millisecond {
					t.Fatal("flight threshold mapping", opts, err)
				}
			}
		})
	}
}
