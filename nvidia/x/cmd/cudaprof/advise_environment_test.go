package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestAdviseEnvironmentNote(t *testing.T) {
	const prefix = "DS4_*"
	testCases := []struct {
		name         string
		base, target *targetEnvironment
		want         string
	}{
		{name: "legacy captures"},
		{
			name:   "same settings with different run digest",
			base:   &targetEnvironment{StampedFor: []string{prefix, "MODE", prefix}, EnvDigest: "base", Env: map[string]string{"MODE": "0"}},
			target: &targetEnvironment{StampedFor: []string{"MODE", prefix}, EnvDigest: "target", Env: map[string]string{"MODE": "0"}},
		},
		{
			name:   "changed and absent versus empty",
			base:   &targetEnvironment{StampedFor: []string{prefix}, Env: map[string]string{"DS4_Z": "old", "DS4_A": ""}},
			target: &targetEnvironment{StampedFor: []string{prefix}, Env: map[string]string{"DS4_Z": "new", "DS4_B": ""}},
			want:   `Stamped runtime settings differ for "DS4_A", "DS4_B", "DS4_Z". Interpret timing deltas in the context of these setting changes.`,
		},
		{
			name:   "incomparable scopes",
			base:   &targetEnvironment{StampedFor: []string{prefix}},
			target: &targetEnvironment{StampedFor: []string{"MODE"}},
			want:   "Environment stamps are missing or cover different selections. Matching runtime settings are unverified.",
		},
		{
			name:   "only one arm has an opt-in stamp",
			base:   &targetEnvironment{EnvDigest: "base"},
			target: &targetEnvironment{StampedFor: []string{prefix}},
			want:   "Environment stamps are missing or cover different selections. Matching runtime settings are unverified.",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			capture := func(target *targetEnvironment) *cudaprof.Capture {
				return testCapture(nil, map[string]any{"target_environment": target})
			}
			got := adviseEnvironmentNote(capture(tc.base), capture(tc.target))
			if got != tc.want {
				t.Fatalf("note = %q, want %q", got, tc.want)
			}
			if strings.Contains(got, "old") || strings.Contains(got, "new") {
				t.Fatalf("note reveals an environment value: %q", got)
			}
		})
	}
}

func TestAdviseBaseReportsStampedSettings(t *testing.T) {
	dir := t.TempDir()
	capture := func(name, value string) string {
		return writeMutatedEngineCapture(t, dir, name, "ours", 1, 450, 25, 100, 0, nil, func(status map[string]any) {
			status["target_environment"] = targetEnvironment{
				StampedFor: []string{"DS4_*"},
				Env:        map[string]string{"DS4_COMPRESSOR": value},
			}
		})
	}
	base := capture("base.pprof", "redacted-base")
	target := capture("target.pprof", "redacted-target")
	out := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-base", base, target})
	})
	var report struct {
		EvidenceGuidance string `json:"evidence_guidance"`
	}
	if err := json.Unmarshal([]byte(out), &report); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(report.EvidenceGuidance, `Stamped runtime settings differ for "DS4_COMPRESSOR".`) {
		t.Fatalf("missing settings note: %q", report.EvidenceGuidance)
	}
	if strings.Contains(out, "redacted-") {
		t.Fatal("advice printed a stamped value")
	}
}
