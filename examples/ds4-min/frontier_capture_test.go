package main

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFrontierCaptureValidation(t *testing.T) {
	dir := t.TempDir()
	prompt := filepath.Join(dir, "prompt.json")
	if err := os.WriteFile(prompt, []byte("[1,2]\n"), 0600); err != nil {
		t.Fatal(err)
	}
	tail := []string{"-model", filepath.Join(dir, "absent.gguf"), "-prompt-tokens", prompt, "-revision", "not-a-build", "-receipt", filepath.Join(dir, "unused.json")}
	for _, tt := range []struct {
		name string
		args []string
		want string // "revision must match" means capture validation and parsing passed
	}{
		{"prefill", []string{"-cuda-profiler-phase", "prefill"}, "generation capture requires"},
		{"stop alone", []string{"-cuda-profiler-stop"}, "cuda-profiler-stop requires generation capture"},
		{"auto backend", []string{"-cuda-profiler-phase", "generation", "-backend", "auto", "-teacher-forced-decode", "-ctx-start", "1024", "-ctx-max", "1024"}, "generation capture requires"},
		{"not forced", []string{"-cuda-profiler-phase", "generation", "-backend", "cuda", "-ctx-start", "1024", "-ctx-max", "1024"}, "generation capture requires"},
		{"two frontiers", []string{"-cuda-profiler-phase", "generation", "-backend", "cuda", "-teacher-forced-decode", "-ctx-start", "1024", "-ctx-max", "2048"}, "generation capture requires"},
		{"no generation", []string{"-cuda-profiler-phase", "generation", "-backend", "cuda", "-teacher-forced-decode", "-ctx-start", "1024", "-ctx-max", "1024", "-gen-tokens", "0"}, "generation capture requires"},
		{"default", nil, "revision must match"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// The test binary has no clean VCS metadata, so any request that
			// passes capture validation and configuration parsing stops at the
			// revision check, before the model is opened.
			err := runFrontierBenchmark(context.Background(), append(tt.args, tail...), io.Discard, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestFrontierCUDAProfilerHooks(t *testing.T) {
	sentinel := errors.New("native sentinel")
	starts, stops := 0, 0
	begin := func() error { starts++; return sentinel }
	end := func() error { stops++; return nil }
	for _, stop := range []bool{false, true} {
		before, after, err := frontierCUDAProfilerHooks("generation", stop, "cuda", true, 1024, 1024, 128, begin, end)
		if err != nil || starts != 0 || stops != 0 {
			t.Fatalf("selection called native: starts=%d stops=%d err=%v", starts, stops, err)
		}
		if !errors.Is(before(), sentinel) || starts != 1 || stops != 0 {
			t.Fatal("before is not the start call")
		}
		if err := after(); err != nil || starts != 1 || stops != 1 {
			t.Fatal("after is not the stop call")
		}
		starts, stops = 0, 0
	}

	before, after, err := frontierCUDAProfilerHooks("", false, "auto", false, 2, 4, 0, begin, end)
	if err != nil || before != nil || after != nil {
		t.Fatal("default capture changed")
	}
	if _, _, err := frontierCUDAProfilerHooks("generation", false, "cuda", true, 1024, 1024, 128, nil, nil); err == nil {
		t.Fatal("missing native calls accepted")
	}
	for _, tt := range []struct {
		name           string
		phase          string
		stop           bool
		backend        string
		forced         bool
		start, maximum int
		generate       int
	}{
		{"stop alone", "", true, "cuda", true, 1024, 1024, 128},
		{"prefill", "prefill", false, "cuda", true, 1024, 1024, 128},
		{"auto", "generation", false, "auto", true, 1024, 1024, 128},
		{"not forced", "generation", false, "cuda", false, 1024, 1024, 128},
		{"two frontiers", "generation", false, "cuda", true, 1024, 2048, 128},
		{"no generation", "generation", false, "cuda", true, 1024, 1024, 0},
	} {
		before, after, err := frontierCUDAProfilerHooks(tt.phase, tt.stop, tt.backend, tt.forced, tt.start, tt.maximum, tt.generate, begin, end)
		if err == nil || before != nil || after != nil || starts != 0 || stops != 0 {
			t.Errorf("%s: accepted or called native: err=%v", tt.name, err)
		}
	}
}
