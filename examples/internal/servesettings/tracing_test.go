package servesettings

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

func ExampleTracing_Resolve() {
	t, err := (Tracing{Mode: "step", Out: "steps.jsonl"}).Resolve()
	fmt.Println(t.StepLogPath, err)
	// Output: steps.jsonl <nil>
}

func TestTracingModeResolution(t *testing.T) {
	for _, tc := range []struct {
		name    string
		values  map[string]any
		wantErr string
		check   func(*testing.T, Tracing)
	}{
		{name: "default", check: func(t *testing.T, v Tracing) {
			if v.Mode != "" || v.Sample != "" || v.Out != "" || v.Telemetry || v.IKETEnabled || v.RequestsEnabled {
				t.Fatalf("default changed: %+v", v)
			}
		}},
		{name: "step", values: map[string]any{"trace.mode": "step", "trace.out": "steps"}, check: func(t *testing.T, v Tracing) {
			if v.StepLogPath != "steps" || !v.Telemetry {
				t.Fatal(v)
			}
		}},
		{name: "kernel", values: map[string]any{"trace.mode": "iket-kernel", "trace.out": "trace"}, check: func(t *testing.T, v Tracing) {
			if !v.IKETEnabled || !strings.Contains(v.IKETOptions, "level=kernel") || v.IKETOTLPOut != "trace" {
				t.Fatal(v)
			}
		}},
		{name: "perfetto only", values: map[string]any{"trace.mode": "iket-stage", "trace.iket_perfetto_out": "trace.pftrace"}},
		{name: "legacy perfetto", values: map[string]any{"trace.iket_perfetto_out": "trace.pftrace"}},
		{name: "request", values: map[string]any{"trace.mode": "iket-warps", "trace.sample": "request", "trace.out": "requests"}, check: func(t *testing.T, v Tracing) {
			if !v.RequestsEnabled || v.RequestsDir != "requests" || v.IKETEnabled || v.IKETOTLPOut != "" {
				t.Fatal(v)
			}
		}},
		{name: "request default directory", values: map[string]any{"trace.mode": "iket-stage", "trace.sample": "request"}, check: func(t *testing.T, v Tracing) {
			if v.RequestsDir != "llama-traces" {
				t.Fatal(v)
			}
		}},
		{name: "tail", values: map[string]any{"trace.mode": "iket-stage", "trace.sample": "tail:20ms", "trace.flight_dir": "flights"}},
		{name: "every", values: map[string]any{"trace.mode": "iket-stage", "trace.out": "trace", "trace.sample": "every:4", "trace.baseline_sample_one_in_n": 3}},
		{name: "invalid mode", values: map[string]any{"trace.mode": "wat"}, wantErr: "trace.mode"},
		{name: "invalid sample", values: map[string]any{"trace.sample": "every:0"}, wantErr: "trace.sample"},
		{name: "overflow sample", values: map[string]any{"trace.sample": "every:1000000001"}, wantErr: "outside"},
		{name: "output without mode", values: map[string]any{"trace.out": "trace"}, wantErr: "requires trace.mode"},
		{name: "off instrumentation", values: map[string]any{"trace.mode": "off", "trace.iket_enabled": true}, wantErr: "compiles IKET out"},
		{name: "off flight", values: map[string]any{"trace.mode": "off", "trace.flight_dir": "flights"}, wantErr: "requires an IKET trace.mode"},
		{name: "off options", values: map[string]any{"trace.mode": "off", "trace.iket_options": "max_spans=10"}, wantErr: "compiles IKET out"},
		{name: "off step log", values: map[string]any{"trace.mode": "off", "serve.step_log_path": "steps"}, wantErr: "contradicts"},
		{name: "step no output", values: map[string]any{"trace.mode": "step"}, wantErr: "requires"},
		{name: "step outputs conflict", values: map[string]any{"trace.mode": "step", "trace.out": "a", "serve.step_log_path": "b"}, wantErr: "different"},
		{name: "host output", values: map[string]any{"trace.mode": "host", "trace.out": "a"}, wantErr: "no in-process output"},
		{name: "kernel no output", values: map[string]any{"trace.mode": "iket-kernel"}, wantErr: "requires an OTLP or Perfetto output"},
		{name: "legacy no output", values: map[string]any{"trace.iket_enabled": true}, wantErr: "requires an OTLP or Perfetto output"},
		{name: "level contradiction", values: map[string]any{"trace.mode": "iket-kernel", "trace.out": "a", "trace.iket_options": "granularity=full"}, wantErr: "contradicts"},
		{name: "allwarps contradiction", values: map[string]any{"trace.mode": "iket-stage", "trace.out": "a", "trace.iket_all_warps": true}, wantErr: "contradicts"},
		{name: "substage contradiction", values: map[string]any{"trace.mode": "iket-kernel", "trace.out": "a", "trace.iket_substages": true}, wantErr: "contradicts"},
		{name: "request continuous contradiction", values: map[string]any{"trace.mode": "iket-stage", "trace.sample": "request", "trace.iket_enabled": true}, wantErr: "contradicts continuous"},
		{name: "request without mode", values: map[string]any{"trace.sample": "request"}, wantErr: "requires an IKET"},
		{name: "tail without flight", values: map[string]any{"trace.mode": "iket-stage", "trace.sample": "tail:20ms"}, wantErr: "requires trace.flight_dir"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := New(Options{Bootstrap: tc.values})
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("got %v, want %s", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			raw := m.Snapshot().Tracing
			resolved, err := raw.Resolve()
			if err != nil {
				t.Fatal(err)
			}
			if m.Snapshot().Tracing != raw {
				t.Fatal("resolution mutated accepted snapshot")
			}
			if tc.check != nil {
				tc.check(t, resolved)
			}
		})
	}
}

func TestTracingModeRestartOnly(t *testing.T) {
	for _, tc := range []struct {
		key   string
		value any
	}{{"trace.mode", "telemetry"}, {"trace.sample", "all"}, {"trace.out", "other"}, {"trace.telemetry", true}} {
		t.Run(tc.key, func(t *testing.T) {
			m, err := New(Options{})
			if err != nil {
				t.Fatal(err)
			}
			before := m.Snapshot()
			result := m.Apply(context.Background(), Update{Layer: "admin", Version: "changed", Values: map[string]any{tc.key: tc.value}})
			if result.ACK || !strings.Contains(result.Error, "requires restart") || m.Snapshot() != before {
				t.Fatalf("restart field activated: %+v", result)
			}
		})
	}
}

func TestTracingDefaultIdentity(t *testing.T) {
	m, err := New(Options{})
	if err != nil {
		t.Fatal(err)
	}
	before := m.Snapshot().Tracing
	got, err := before.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if got != before {
		t.Fatalf("default tracing changed: got%+v want%+v", got, before)
	}
}

func TestTracingKernelSubstageContradictions(t *testing.T) {
	for _, value := range []string{"sub_stages=1", "substages=1", "substages:on", "sub_stages:on", "sub_stages=yes", "sub_stages=true"} {
		t.Run(value, func(t *testing.T) {
			_, err := New(Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.out": "trace", "trace.iket_options": value}})
			if err == nil || !strings.Contains(err.Error(), "sub-stages contradict") {
				t.Fatalf("accepted kernel substage %s: %v", value, err)
			}
		})
	}
}

func ExampleBootstrapEnvironment() {
	values, _, err := BootstrapEnvironment(map[string]string{"trace-mode": "telemetry"})
	fmt.Println(values["trace.mode"], err)
	// Output: telemetry <nil>
}

func TestBootstrapEnvironmentRegistryIngress(t *testing.T) {
	t.Setenv("LLAMA_INFER_FP8_KV", "1")
	t.Setenv("LLAMA_SERVE_UNREGISTERED_MUTANT", "1")
	values, sources, err := BootstrapEnvironment(nil)
	if err != nil {
		t.Fatal(err)
	}
	if values["kv.fp8_enabled"] != true || sources["kv.fp8_enabled"] != "bootstrap_env" {
		t.Fatalf("registered ingress missing: %v %v", values, sources)
	}
	if _, ok := values["LLAMA_SERVE_UNREGISTERED_MUTANT"]; ok {
		t.Fatal("unregistered environment admitted")
	}
	values, _, err = BootstrapEnvironment(map[string]string{"trace-mode": "off"})
	if err != nil || values["trace.mode"] != "off" {
		t.Fatal(values, err)
	}
}

func TestRequestPhasesBootstrap(t *testing.T) {
	for _, tt := range []struct {
		flags map[string]string
		ok    bool
	}{
		{map[string]string{"trace-request-phases-out": "phases.jsonl", "trace-request-phases-queue": "16"}, true},
		{map[string]string{"trace-request-phases-queue": "0"}, false},
		{map[string]string{"trace-request-phases-queue": "1048577"}, false},
	} {
		values, sources, err := BootstrapValues(tt.flags, nil)
		if err != nil {
			t.Fatal(err)
		}
		m, err := New(Options{Bootstrap: values, BootstrapSources: sources})
		if (err == nil) != tt.ok {
			t.Errorf("%v: err = %v, want ok %v", tt.flags, err, tt.ok)
			continue
		}
		if tt.ok {
			if got := m.Snapshot().Tracing; got.RequestPhasesOut != "phases.jsonl" || got.RequestPhasesQueue != 16 {
				t.Errorf("%v: snapshot %q %d", tt.flags, got.RequestPhasesOut, got.RequestPhasesQueue)
			}
		}
	}
}
