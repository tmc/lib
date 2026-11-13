package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

func TestNVRTCStaticOptions(t *testing.T) {
	path := filepath.Join(t.TempDir(), "flags.gen.go")
	generateNvrtcFlags(path, "nvrtc", nvrtcKnownOptions, nil)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"func ValidateOption(flag string) error", "unknown option", "all-warnings"} {
		if !strings.Contains(string(data), want) {
			t.Errorf("missing %q", want)
		}
	}
	for _, name := range []string{"func OptionRequirement", "func ValidateOptionSyntax", "Requires CUDA"} {
		if strings.Contains(string(data), name) {
			t.Errorf("deferred option metadata %q generated", name)
		}
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(path), "option-availability.gen.json")); !os.IsNotExist(err) {
		t.Fatalf("unexpected companion metadata: %v", err)
	}
}

func TestEnrichNvrtcSpecs(t *testing.T) {
	nvcc := func(major, minor int, text string) toolVersionData {
		opts, err := cudatool.ParseText(text)
		if err != nil {
			t.Fatal(err)
		}
		return toolVersionData{tool: "nvcc", version: cudatool.Version{Major: major, Minor: minor}, options: opts}
	}
	data := []toolVersionData{
		nvcc(13, 5, "--gpu-architecture value short=-arch values=sm_90,sm_100"),
		nvcc(12, 2, "--gpu-architecture value short=-arch values=sm_75"),
	}
	specs := []nvrtcOptionSpec{
		{Name: "--gpu-architecture", Arity: "value"},
		{Name: "--std", Arity: "value", Values: []string{"c++17"}},
	}
	got := enrichNvrtcSpecs(specs, data)
	if want := []string{"sm_90", "sm_100"}; !slices.Equal(got[0].Values, want) {
		t.Errorf("gpu-architecture values = %v, want %v from the newest nvcc", got[0].Values, want)
	}
	if got[0].Short != "-arch" {
		t.Errorf("gpu-architecture short = %q, want -arch", got[0].Short)
	}
	if want := []string{"c++17"}; !slices.Equal(got[1].Values, want) {
		t.Errorf("std values = %v, want the spec's own %v", got[1].Values, want)
	}
	if specs[0].Values != nil {
		t.Error("enrichNvrtcSpecs modified its input")
	}
}
