package main

import (
	"bufio"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// readTextCapture reads a testdata/kerneltime capture: a "window START
// STOP" line and "kernel NAME START END" lines, with # comments.
func readTextCapture(t *testing.T, path string) *cudacapture.Capture {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var recs []rec
	var start, stop uint64
	s := bufio.NewScanner(f)
	for line := 1; s.Scan(); line++ {
		text := strings.TrimSpace(s.Text())
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		var r rec
		if n, _ := fmt.Sscanf(text, "window %d %d", &start, &stop); n == 2 {
			continue
		}
		if n, _ := fmt.Sscanf(text, "kernel %s %d %d", &r.name, &r.start, &r.end); n != 3 {
			t.Fatalf("%s:%d: cannot parse %q", path, line, text)
		}
		r.subtype = "kernel"
		recs = append(recs, r)
	}
	if err := s.Err(); err != nil {
		t.Fatal(err)
	}
	if len(recs) == 0 || stop <= start {
		t.Fatalf("%s: %d kernels in window [%d,%d)", path, len(recs), start, stop)
	}
	return compareCapture(recs, phaseStatus(start, stop))
}

// TestKernelTimeGolden runs "cudaprof kernels" and "cudaprof compare" as
// the command line does, on capture files written from the two captures
// checked in under testdata/kerneltime, and checks their reports: the
// per-kernel launch counts with mean and median time per launch, and the
// per-kernel time delta split into its launch-count and per-launch parts.
// Run with -update to rewrite the golden files.
func TestKernelTimeGolden(t *testing.T) {
	dir := t.TempDir()
	paths := map[string]string{}
	for _, side := range []string{"base", "target"} {
		paths[side] = filepath.Join(dir, side+".pprof")
		f, err := os.Create(paths[side])
		if err != nil {
			t.Fatal(err)
		}
		if err := cudacapture.Write(f, readTextCapture(t, filepath.Join("testdata", "kerneltime", side+".capture"))); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	tests := []struct {
		golden string
		run    func(*bytes.Buffer) error
	}{
		{"kernels-base.txt", func(out *bytes.Buffer) error { return runKernelsCommand([]string{paths["base"]}, out) }},
		{"kernels-target.txt", func(out *bytes.Buffer) error { return runKernelsCommand([]string{paths["target"]}, out) }},
		{"compare.txt", func(out *bytes.Buffer) error { return runCompareCommand([]string{paths["base"], paths["target"]}, out) }},
	}
	for _, tt := range tests {
		t.Run(tt.golden, func(t *testing.T) {
			var out bytes.Buffer
			if err := tt.run(&out); err != nil {
				t.Fatal(err)
			}
			got := bytes.ReplaceAll(out.Bytes(), []byte(dir), []byte("DIR"))
			checkGolden(t, filepath.Join("testdata", "kerneltime", tt.golden), got)
		})
	}
}
