package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
)

func TestRunSanitizeCLI(t *testing.T) {
	t.Parallel()
	var stdout, stderr bytes.Buffer
	if code := runSanitize([]string{"-h"}, &stdout, &stderr); code != 0 {
		t.Fatalf("-h exit = %d, want 0 (stderr=%s)", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "cudavet sanitize") || !strings.Contains(stderr.String(), "-pkg") {
		t.Fatalf("expected usage with -pkg in stderr, got %q", stderr.String())
	}

	stderr.Reset()
	if code := runSanitize([]string{"-tool", "bogus", "true"}, &stdout, &stderr); code != 2 {
		t.Fatalf("bad -tool exit = %d, want 2", code)
	}
	if !strings.Contains(stderr.String(), "unknown -tool") {
		t.Fatalf("expected unknown -tool error, got %q", stderr.String())
	}

	stderr.Reset()
	if code := runSanitize([]string{"-pkg", "./x/obs/sancheck", "-tools", "bogus"}, &stdout, &stderr); code != 2 {
		t.Fatalf("bad -tools exit = %d, want 2", code)
	}
	if !strings.Contains(stderr.String(), "unknown tool") {
		t.Fatalf("expected unknown tool error, got %q", stderr.String())
	}
}

func TestBuildGoTestCompileArgs(t *testing.T) {
	t.Parallel()
	got := buildGoTestCompileArgs(pkgSanitizeConfig{
		Pkg:  "./x/obs/sancheck",
		Tags: "sanitizer",
	}, "/tmp/sancheck.test")
	want := []string{"test", "-c", "-tags", "sanitizer", "-o", "/tmp/sancheck.test", "./x/obs/sancheck"}
	if !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestBuildPkgToolCommand(t *testing.T) {
	t.Parallel()
	cfg := pkgSanitizeConfig{
		Pkg:          "./x/obs/sancheck",
		Kernels:      "shortconv_bf16,SampleRows",
		Filter:       "paralleldraft",
		RunRegex:     "^TestLibNvidia",
		DumpCubinDir: "/tmp/cubins",
	}

	cmd, args, env, err := buildPkgToolCommand(cfg, "/usr/local/cuda-13.5/bin/compute-sanitizer", "/tmp/sancheck.test", sancheck.ToolSanpatch, "/tmp/out/sanpatch")
	if err != nil {
		t.Fatalf("sanpatch: %v", err)
	}
	if cmd != "/tmp/sancheck.test" {
		t.Fatalf("sanpatch cmd = %q, want /tmp/sancheck.test", cmd)
	}
	if !slices.Equal(args, []string{"-test.v", "-test.run=^TestLibNvidia"}) {
		t.Fatalf("sanpatch args = %v", args)
	}
	for _, wantEnv := range []string{
		"SANCHECK_MODE=sanpatch",
		"SANCHECK_KERNELS=shortconv_bf16,SampleRows",
		"SANCHECK_FILTER=paralleldraft",
		"SANCHECK_RECEIPT_DIR=/tmp/out/sanpatch",
		"SANCHECK_DUMP_CUBIN_DIR=/tmp/cubins",
	} {
		if !slices.Contains(env, wantEnv) {
			t.Fatalf("sanpatch env missing %q: %v", wantEnv, env)
		}
	}

	cmd, args, env, err = buildPkgToolCommand(cfg, "/usr/local/cuda-13.5/bin/compute-sanitizer", "/tmp/sancheck.test", sancheck.ToolMemcheck, "/tmp/out/memcheck")
	if err != nil {
		t.Fatalf("memcheck: %v", err)
	}
	if cmd != "/usr/local/cuda-13.5/bin/compute-sanitizer" {
		t.Fatalf("memcheck cmd = %q", cmd)
	}
	wantArgs := []string{"--tool", "memcheck", "--leak-check=full", "--error-exitcode=1", "/tmp/sancheck.test", "-test.v", "-test.run=^TestLibNvidia"}
	if !slices.Equal(args, wantArgs) {
		t.Fatalf("memcheck args = %v, want %v", args, wantArgs)
	}
	if !slices.Contains(env, "SANCHECK_MODE=external") || !slices.Contains(env, "SANCHECK_KERNELS=shortconv_bf16,SampleRows") {
		t.Fatalf("memcheck env = %v", env)
	}
}

func TestCollectToolReceipts(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	r := &sancheck.Receipt{
		Format:          sancheck.FormatVersion,
		Verdict:         receipt.Fail,
		KernelsChecked:  2,
		KernelsExcluded: 1,
		KernelsTotal:    3,
		SoundnessBugs: []sancheck.SoundnessBug{
			{
				Code:          "PROVER_SOUNDNESS_BUG",
				Kernel:        "shortconv_bf16",
				Check:         "smembounds",
				StaticVerdict: "SharedInBounds",
				DynamicTool:   sancheck.ToolMemcheck,
				Message:       "contradiction",
			},
		},
	}
	if err := r.WriteJSON(filepath.Join(dir, "gate.json")); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	bugs, checked, excluded, total := collectToolReceipts(dir)
	if len(bugs) != 1 || bugs[0].Code != "PROVER_SOUNDNESS_BUG" {
		t.Fatalf("bugs = %+v, want 1 soundness bug", bugs)
	}
	if checked != 2 || excluded != 1 || total != 3 {
		t.Fatalf("counts = (%d,%d,%d), want (2,1,3)", checked, excluded, total)
	}
}

func TestResolvePkgDir(t *testing.T) {
	t.Parallel()
	dir, err := resolvePkgDir(context.Background(), "../../obs/sancheck")
	if err != nil {
		t.Fatalf("resolvePkgDir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "sancheck.go")); err != nil {
		t.Fatalf("resolved dir %q missing sancheck.go: %v", dir, err)
	}
}
