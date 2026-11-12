package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// TestMain gives the package's captures a scratch root of their own, removed
// when the tests finish, so that a test run adds nothing to the directory a
// user's captures share. The root is named, not created: a test binary that
// re-executes itself as a capture target makes nothing it would then leave.
func TestMain(m *testing.M) {
	if os.Getenv(captureScratchEnv) != "" {
		os.Exit(m.Run())
	}
	root := filepath.Join(os.TempDir(), fmt.Sprintf("cudaprof-test-scratch-%d", os.Getpid()))
	os.Setenv(captureScratchEnv, root)
	code := m.Run()
	os.RemoveAll(root)
	os.Exit(code)
}

// TestCaptureScratch checks that a capture command leaves no session
// directory behind unless it was asked to or could not write its output, and
// that neither status then names a directory that is gone.
func TestCaptureScratch(t *testing.T) {
	tests := []struct {
		name    string
		flags   func(dir string) []string
		command []string
		wantErr bool
		noWrite bool   // the capture encoder fails
		kept    string // reason stderr gives for a kept directory; "" for none kept
	}{
		{name: "published", flags: func(dir string) []string { return []string{"-o", filepath.Join(dir, "c.pprof")} }, command: []string{"true"}},
		{name: "no output", flags: func(string) []string { return nil }, command: []string{"true"}},
		{name: "target fails", flags: func(dir string) []string { return []string{"-o", filepath.Join(dir, "c.pprof")} }, command: []string{"sh", "-c", "exit 3"}, wantErr: true},
		{name: "keep-scratch", flags: func(dir string) []string { return []string{"--keep-scratch", "-o", filepath.Join(dir, "c.pprof")} }, command: []string{"true"}, kept: "--keep-scratch"},
		{name: "output not written", flags: func(dir string) []string { return []string{"-o", filepath.Join(dir, "c.pprof")} }, command: []string{"true"}, wantErr: true, noWrite: true, kept: "the capture output was not written"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			root, dir := t.TempDir(), t.TempDir()
			t.Setenv(captureScratchEnv, root)
			if tt.noWrite {
				orig := writeCaptureLimits
				t.Cleanup(func() { writeCaptureLimits = orig })
				writeCaptureLimits = func(io.Writer, *cudacapture.Capture, cudacapture.Limits) error {
					return errors.New("encode failed")
				}
			}
			args := append([]string{"--no-inject"}, tt.flags(dir)...)
			opts, err := parseCaptureArgs(append(append(args, "--"), tt.command...))
			if err != nil {
				t.Fatal(err)
			}
			var stdout, stderr bytes.Buffer
			status, err := captureCommand(opts, "", false, &stdout, &stderr)
			if (err != nil) != tt.wantErr {
				t.Fatalf("captureCommand error = %v, want an error: %v\n%s", err, tt.wantErr, stderr.String())
			}
			entries, err := os.ReadDir(root)
			if err != nil {
				t.Fatal(err)
			}
			named := ""
			if status != nil {
				named = status.ScratchDir
			}
			if tt.kept == "" {
				if len(entries) != 0 {
					t.Errorf("capture left %d entries in its scratch root, first %s", len(entries), entries[0].Name())
				}
				if named != "" {
					t.Errorf("status names scratch directory %s, which was removed", named)
				}
				if strings.Contains(stdout.String(), "scratch_dir") {
					t.Errorf("status on stdout names a scratch directory:\n%s", stdout.String())
				}
			} else {
				if len(entries) != 1 {
					t.Fatalf("scratch root holds %d entries, want the one kept session", len(entries))
				}
				session := filepath.Join(root, entries[0].Name())
				if want := "cudaprof: kept capture scratch " + session + ": " + tt.kept + "\n"; !strings.Contains(stderr.String(), want) {
					t.Errorf("stderr = %q, want %q", stderr.String(), want)
				}
				if status != nil && named != session {
					t.Errorf("status names scratch directory %q, want %q", named, session)
				}
			}
			if opts.Output == "" || tt.noWrite {
				return
			}
			cap, err := readCapturePath(opts.Output)
			if err != nil {
				t.Fatal(err)
			}
			var embedded struct {
				Status struct {
					ScratchDir string `json:"scratch_dir"`
				} `json:"status"`
			}
			if err := json.Unmarshal(cap.Files["capture-status.json"], &embedded); err != nil {
				t.Fatal(err)
			}
			if embedded.Status.ScratchDir != named {
				t.Errorf("written capture names scratch directory %q, the status %q", embedded.Status.ScratchDir, named)
			}
		})
	}
}
