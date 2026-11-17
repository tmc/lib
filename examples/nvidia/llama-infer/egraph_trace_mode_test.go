package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestResolveEgraphTracing(t *testing.T) {
	mode := func(s string) cudaprof.TraceMode {
		m, err := cudaprof.ParseTraceMode(s)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	sample := func(s string) cudaprof.TraceSample {
		v, err := cudaprof.ParseTraceSample(s)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	tests := []struct {
		name string
		in   egraphTraceInputs
		want egraphTracing // ignored when err is set
		err  string
	}{
		{"no mode", egraphTraceInputs{}, egraphTracing{}, ""},
		{"old egraph-iket", egraphTraceInputs{EgraphIKET: "t.jsonl"},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, IKETOut: "t.jsonl"}, ""},
		{"old egraph-iket mega", egraphTraceInputs{EgraphIKET: "t.jsonl", Mega: true},
			egraphTracing{Mode: cudaprof.TraceModeIKETStage, IKETOut: "t.jsonl", Stages: true}, ""},
		{"old step-times", egraphTraceInputs{StepTimes: true},
			egraphTracing{Mode: cudaprof.TraceModeStep, StepTimes: true}, ""},
		{"off", egraphTraceInputs{Mode: mode("off"), ModeSet: true},
			egraphTracing{Mode: cudaprof.TraceModeOff, ModeSet: true}, ""},
		{"off with telemetry", egraphTraceInputs{Mode: mode("off"), ModeSet: true, Telemetry: true},
			egraphTracing{Mode: cudaprof.TraceModeOff, ModeSet: true, Telemetry: true}, ""},
		{"old egraph-iket with telemetry", egraphTraceInputs{EgraphIKET: "t.jsonl", Telemetry: true},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, IKETOut: "t.jsonl", Telemetry: true}, ""},
		{"telemetry", egraphTraceInputs{Mode: mode("telemetry"), ModeSet: true},
			egraphTracing{Mode: cudaprof.TraceModeTelemetry, ModeSet: true, Telemetry: true}, ""},
		{"step to perfetto", egraphTraceInputs{Mode: mode("step"), ModeSet: true, TraceOut: "s.pftrace"},
			egraphTracing{Mode: cudaprof.TraceModeStep, ModeSet: true, Trace: "s.pftrace", StepTimes: true, Telemetry: true}, ""},
		{"step alone", egraphTraceInputs{Mode: mode("step"), ModeSet: true},
			egraphTracing{Mode: cudaprof.TraceModeStep, ModeSet: true, StepTimes: true, Telemetry: true}, ""},
		{"host", egraphTraceInputs{Mode: mode("host"), ModeSet: true},
			egraphTracing{Mode: cudaprof.TraceModeHost, ModeSet: true, Telemetry: true}, ""},
		{"kernel-timestamps with step timer", egraphTraceInputs{Mode: mode("kernel-timestamps"), ModeSet: true, StepTimes: true},
			egraphTracing{Mode: cudaprof.TraceModeKernelTimestamps, ModeSet: true, StepTimes: true, Telemetry: true}, ""},
		{"iket-kernel", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "k.jsonl"},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, ModeSet: true, IKETOut: "k.jsonl", Telemetry: true}, ""},
		{"iket-kernel mega drops stages", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "k.jsonl", Mega: true},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, ModeSet: true, IKETOut: "k.jsonl", Telemetry: true}, ""},
		{"iket-kernel same egraph-iket", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "k.jsonl", EgraphIKET: "k.jsonl"},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, ModeSet: true, IKETOut: "k.jsonl", Telemetry: true}, ""},
		{"iket-kernel every:4", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, EgraphIKET: "k.jsonl", Sample: sample("every:4")},
			egraphTracing{Mode: cudaprof.TraceModeIKETKernel, ModeSet: true, IKETOut: "k.jsonl", Sample: sample("every:4"), Telemetry: true}, ""},
		{"iket-stage mega", egraphTraceInputs{Mode: mode("iket-stage"), ModeSet: true, TraceOut: "s.jsonl", Mega: true},
			egraphTracing{Mode: cudaprof.TraceModeIKETStage, ModeSet: true, IKETOut: "s.jsonl", Stages: true, Telemetry: true}, ""},

		{"off refuses egraph-iket", egraphTraceInputs{Mode: mode("off"), ModeSet: true, EgraphIKET: "t.jsonl"}, egraphTracing{}, "compiles IKET out"},
		{"off refuses step timer", egraphTraceInputs{Mode: mode("off"), ModeSet: true, StepTimes: true}, egraphTracing{}, "off contradicts"},
		{"telemetry refuses egraph-iket", egraphTraceInputs{Mode: mode("telemetry"), ModeSet: true, EgraphIKET: "t.jsonl"}, egraphTracing{}, "compiles IKET out"},
		{"host refuses trace-out", egraphTraceInputs{Mode: mode("host"), ModeSet: true, TraceOut: "x"}, egraphTracing{}, "nothing to write"},
		{"step refuses two timelines", egraphTraceInputs{Mode: mode("step"), ModeSet: true, TraceOut: "a", Trace: "b"}, egraphTracing{}, "two timelines"},
		{"step refuses every:N", egraphTraceInputs{Mode: mode("step"), ModeSet: true, Sample: sample("every:2")}, egraphTracing{}, "needs an IKET -trace-mode"},
		{"iket-kernel needs output", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true}, egraphTracing{}, "needs an output"},
		{"iket-kernel two outputs", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "a", EgraphIKET: "b"}, egraphTracing{}, "two OTLP outputs"},
		{"iket-stage needs mega", egraphTraceInputs{Mode: mode("iket-stage"), ModeSet: true, TraceOut: "s"}, egraphTracing{}, "needs -egraph-mega"},
		{"iket-warps refused", egraphTraceInputs{Mode: mode("iket-warps"), ModeSet: true, TraceOut: "w", Mega: true}, egraphTracing{}, "no per-warp spans"},
		{"request refused", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "k", Sample: sample("request")}, egraphTracing{}, "serves none"},
		{"tail refused", egraphTraceInputs{Mode: mode("iket-kernel"), ModeSet: true, TraceOut: "k", Sample: sample("tail:50ms")}, egraphTracing{}, "flight recorder"},
		{"trace-out needs mode", egraphTraceInputs{TraceOut: "x"}, egraphTracing{}, "needs a -trace-mode"},
		{"old every:N needs IKET", egraphTraceInputs{Sample: sample("every:2")}, egraphTracing{}, "needs IKET"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveEgraphTracing(tt.in)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("resolveEgraphTracing(%+v) = %+v, %v; want an error containing %q", tt.in, got, err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("resolveEgraphTracing(%+v)\n\t= %+v\n\twant %+v", tt.in, got, tt.want)
			}
		})
	}
}

// TestTraceModeValueReset checks that setting -trace-mode to its default,
// as flag set copies in the tests do, unsets it.
func TestTraceModeValueReset(t *testing.T) {
	var v traceModeValue
	if err := v.Set("iket-kernel"); err != nil || !v.set {
		t.Fatalf("Set(iket-kernel) = %v, set %v", err, v.set)
	}
	if err := v.Set(""); err != nil || v.set || v.String() != "" {
		t.Errorf("Set(\"\") = %v, value %+v; want unset", err, v)
	}
	if err := v.Set("bogus"); err == nil {
		t.Error("Set(bogus) succeeded")
	}
}
