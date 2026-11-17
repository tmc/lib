package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// An architecture outside the option's value list must report the allowed
// values, so the generated value-list check comes before the
// compute_/sm_/lto_ prefix check.
func TestNVRTCArchitectureValueListFirst(t *testing.T) {
	path := filepath.Join(t.TempDir(), "flags.gen.go")
	specs := []nvrtcOptionSpec{{Name: "--gpu-architecture", Short: "-arch", Arity: "value", Values: []string{"compute_90", "sm_90"}}}
	generateNvrtcFlags(path, "nvrtc", specs, nil)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	src := string(data)
	values := strings.Index(src, "(allowed: %s)")
	arch := strings.Index(src, "invalid architecture")
	if values < 0 || arch < 0 {
		t.Fatalf("generated checks missing: value list at %d, architecture at %d", values, arch)
	}
	if arch < values {
		t.Errorf("architecture prefix check at offset %d precedes the value-list check at %d", arch, values)
	}
}
