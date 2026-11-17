package nvl72doctorcmd

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// TestRunNCCL runs runNCCL against fake child probes.
func TestRunNCCL(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs a shell script")
	}
	tests := []struct {
		name    string
		script  string
		timeout time.Duration
		results int
		err     string
	}{
		{name: "ok", script: `echo '[{"op":"x","ranks":1,"bytes":1024}]'`, results: 2},
		{name: "exit", script: `echo boom >&2; exit 3`, err: "boom"},
		{name: "hang", script: `exec sleep 60`, timeout: 200 * time.Millisecond, err: "timed out after 200ms"},
		{name: "json", script: `echo nope`, err: "invalid character"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			exe := filepath.Join(t.TempDir(), "probe")
			if err := os.WriteFile(exe, []byte("#!/bin/sh\n"+tt.script+"\n"), 0o755); err != nil {
				t.Fatal(err)
			}
			defer func(f func() (string, error)) { executable = f }(executable)
			executable = func() (string, error) { return exe, nil }
			timeout := tt.timeout
			if timeout == 0 {
				timeout = 30 * time.Second
				if dl, ok := t.Deadline(); ok {
					timeout = time.Until(dl) / 2
				}
			}
			rs, err := runNCCL(context.Background(), 1, 1<<10, timeout)
			if len(rs) != tt.results {
				t.Errorf("got %d results, want %d", len(rs), tt.results)
			}
			switch {
			case tt.err == "" && err != nil:
				t.Errorf("err = %v, want nil", err)
			case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
				t.Errorf("err = %v, want %q", err, tt.err)
			}
		})
	}
}
