package main

import (
	"bytes"
	"path/filepath"
	"regexp"
	"testing"
)

func TestRun(t *testing.T) {
	tests := []struct {
		name       string
		files      []string
		stats      bool
		wantStatus int
		wantStdout string // regexp; empty means no output
		wantStderr []string
	}{
		{name: "clean", files: []string{"clean.ptx"}, wantStatus: 0},
		{
			name:       "warning",
			files:      []string{"warning.ptx"},
			wantStatus: 0,
			wantStdout: `warning.ptx:[0-9]+: warning: index-overflow: k: possible 2\^32 overflow; safe iff p0\*p0 <= 4294967295`,
		},
		{
			name:       "error",
			files:      []string{"error.ptx"},
			wantStatus: 1,
			wantStdout: `error.ptx:5: error: cluster-barrier: k:`,
		},
		{
			name:       "read and parse errors",
			files:      []string{"absent.ptx", "malformed.txt", "error.ptx"},
			wantStatus: 2,
			wantStdout: `error.ptx:5: error: cluster-barrier: k:`,
			wantStderr: []string{"absent.ptx", "malformed.txt"},
		},
		{
			name:       "stats",
			files:      []string{"warning.ptx"},
			stats:      true,
			wantStatus: 0,
			wantStdout: `index-overflow`,
			wantStderr: []string{
				"warning.ptx: range pass: 1 index sites: 1 overflow-witness, 0 proved-safe, 0 unranged by analysis, 0 unranged by work budget",
				"warning.ptx: cross-cta: ",
			},
		},
		{
			name:       "stats budget",
			files:      []string{"../../../cudahazard/ptxhazard/testdata/range/budget_rotate.ptx"},
			stats:      true,
			wantStatus: 0,
			wantStdout: `warning: range-budget: rotate: range pass work budget exhausted; 21 index sites unranged`,
			wantStderr: []string{": range pass: 21 index sites: 0 overflow-witness, 0 proved-safe, 0 unranged by analysis, 21 unranged by work budget"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var paths []string
			for _, f := range tt.files {
				paths = append(paths, filepath.Join("testdata", f))
			}
			var stdout, stderr bytes.Buffer
			if got := run(paths, tt.stats, &stdout, &stderr); got != tt.wantStatus {
				t.Errorf("status = %d, want %d\nstdout:\n%s\nstderr:\n%s", got, tt.wantStatus, &stdout, &stderr)
			}
			if tt.wantStdout == "" {
				if stdout.Len() != 0 {
					t.Errorf("stdout = %q, want empty", &stdout)
				}
			} else if !regexp.MustCompile(tt.wantStdout).Match(stdout.Bytes()) {
				t.Errorf("stdout = %q, want match %q", &stdout, tt.wantStdout)
			}
			for _, s := range tt.wantStderr {
				if !bytes.Contains(stderr.Bytes(), []byte(s)) {
					t.Errorf("stderr = %q, want it to mention %q", &stderr, s)
				}
			}
		})
	}
}
