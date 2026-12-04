package afmoe

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// compileHazardPTX compiles the embedded kernel source without a GPU.
func compileHazardPTX(t *testing.T, src, arch string, opts ...string) string {
	t.Helper()
	nvcc, err := exec.LookPath("nvcc")
	if err != nil {
		t.Skip("nvcc unavailable")
	}
	dir := t.TempDir()
	cu := filepath.Join(dir, "kernel.cu")
	ptx := filepath.Join(dir, "kernel.ptx")
	if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"-ptx", "-std=c++17", "-arch=" + arch}, opts...)
	args = append(args, "-o", ptx, cu)
	if out, err := exec.CommandContext(t.Context(), nvcc, args...).CombinedOutput(); err != nil {
		t.Fatalf("nvcc %v: %v\n%s", args, err, out)
	}
	b, err := os.ReadFile(ptx)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
