// Copyright 2026 The Authors. All rights reserved.

package ckpt

import (
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func TestSaveLoadFloat32RoundtripAndChecksum(t *testing.T) {
	dir := t.TempDir()
	in := map[string]Float32Tensor{
		"embed.weight": {Shape: []int{2, 3}, Data: []float32{0.5, -1.25, 3.0, 0.0, 1e-5, -42.5}},
		"norm":         {Shape: []int{3}, Data: []float32{1.0, 1.0, 1.0}},
		"scale":        {Data: []float32{0.125}},
	}
	m, err := SaveFloat32(dir, "init_weights.bin", in, map[string]any{"step": 0, "seed": 42})
	if err != nil {
		t.Fatalf("SaveFloat32: %v", err)
	}
	if m.Format != FormatV1 || m.File != "init_weights.bin" || len(m.SHA256) != 64 {
		t.Fatalf("unexpected manifest: %+v", m)
	}

	got, m2, err := LoadFloat32(dir)
	if err != nil {
		t.Fatalf("LoadFloat32: %v", err)
	}
	if m2.SHA256 != m.SHA256 {
		t.Fatalf("loaded checksum %q, want %q", m2.SHA256, m.SHA256)
	}
	for _, tensor := range m2.Tensors {
		if tensor.Shape == nil {
			t.Errorf("tensor %q has a null shape, want a JSON array", tensor.Name)
		}
	}
	checkTensors(t, got, in)

	// Mutate one byte in binary file: LoadFloat32 must reject checksum mismatch.
	binPath := filepath.Join(dir, "init_weights.bin")
	raw, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatal(err)
	}
	raw[0] ^= 0xFF
	if err := os.WriteFile(binPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadFloat32(dir); err == nil {
		t.Fatalf("expected checksum error after corrupting weights file")
	}
}

func TestPyTorchExportImportRoundtrip(t *testing.T) {
	dir := t.TempDir()
	goDir := filepath.Join(dir, "go_ckpt")
	ptPath := filepath.Join(dir, "model.pt")
	rtDir := filepath.Join(dir, "py_ckpt")

	in := map[string]Float32Tensor{
		"embed.weight":           {Shape: []int{4, 2}, Data: []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8}},
		"empty":                  {Shape: []int{0, 2}},
		"layers.0.q_proj.weight": {Shape: []int{2, 2}, Data: []float32{1.0, 2.0, 3.0, 4.0}},
		"norm":                   {Shape: []int{2}, Data: []float32{1.0, 1.5}},
		"scale":                  {Data: []float32{0.125}},
	}
	if _, err := SaveFloat32(goDir, "weights.bin", in, map[string]any{"seed": 0}); err != nil {
		t.Fatalf("SaveFloat32: %v", err)
	}

	ctx := testdeadline.Context(t)
	cmd := testdeadline.Command(ctx, "python3", "-B", "testdata/roundtrip.py", goDir, ptPath, rtDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		var exit *exec.ExitError
		switch {
		case errors.Is(err, exec.ErrNotFound):
			t.Skip("python3 not installed")
		case errors.As(err, &exit) && exit.ExitCode() == 77:
			t.Skip("torch not installed")
		}
		t.Fatalf("PyTorch round trip: %v\n%s", testdeadline.Err(ctx, err), out)
	}

	got, _, err := LoadFloat32(rtDir)
	if err != nil {
		t.Fatalf("LoadFloat32(rtDir): %v", err)
	}
	checkTensors(t, got, in)
}

func checkTensors(t *testing.T, got, want map[string]Float32Tensor) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("got %d tensors, want %d", len(got), len(want))
	}
	for name, w := range want {
		g, ok := got[name]
		if !ok {
			t.Errorf("missing tensor %q", name)
			continue
		}
		if !slices.Equal(g.Shape, w.Shape) {
			t.Errorf("tensor %q shape = %v, want %v", name, g.Shape, w.Shape)
		}
		if len(g.Data) != len(w.Data) {
			t.Errorf("tensor %q length = %d, want %d", name, len(g.Data), len(w.Data))
			continue
		}
		for i, v := range w.Data {
			if math.Float32bits(g.Data[i]) != math.Float32bits(v) {
				t.Errorf("tensor %q[%d] = %v, want %v", name, i, g.Data[i], v)
			}
		}
	}
}
