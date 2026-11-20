//go:build !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestCheckGenericServing(t *testing.T) {
	tests := []struct {
		name string
		edit func(*servesettings.Snapshot)
		want string
	}{
		{"default", func(*servesettings.Snapshot) {}, ""},
		{"step log", func(s *servesettings.Snapshot) { s.Tracing.StepLogPath = "steps.jsonl" }, "serve.step_log_path"},
		{"step trace mode", func(s *servesettings.Snapshot) { s.Tracing.Mode, s.Tracing.Out = "step", "steps.jsonl" }, "serve.step_log_path"},
		{"prefix cache", func(s *servesettings.Snapshot) { s.Prefill.PrefixCache = true }, "serve.prefix_cache"},
		{"exact fp8", func(s *servesettings.Snapshot) { s.Compiler.FP8Exact = true }, "serve.fp8_exact"},
		{"nvfp4 kv", func(s *servesettings.Snapshot) { s.Model.NVFP4KV = true }, "kv.nvfp4_enabled"},
		{"green split off", func(s *servesettings.Snapshot) { s.Scheduler.GreenDecodeSMs = "off" }, ""},
		{"green split", func(s *servesettings.Snapshot) { s.Scheduler.GreenDecodeSMs = "24" }, "serve.green_decode_sms"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := *defaultServeSettingsSnapshot()
			tt.edit(&s)
			err := checkGenericServing(WeightF32, &s)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("checkGenericServing: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) || !strings.Contains(err.Error(), "f32") {
				t.Fatalf("checkGenericServing = %v, want an f32 refusal naming %s", err, tt.want)
			}
		})
	}
}
