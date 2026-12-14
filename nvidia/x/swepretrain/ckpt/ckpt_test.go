// Copyright 2026 The Authors. All rights reserved.

package ckpt

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestSaveLoadFloat32RoundtripAndChecksum(t *testing.T) {
	dir := t.TempDir()
	in := map[string]Float32Tensor{
		"embed.weight": {Shape: []int{2, 3}, Data: []float32{0.5, -1.25, 3.0, 0.0, 1e-5, -42.5}},
		"norm":         {Shape: []int{3}, Data: []float32{1.0, 1.0, 1.0}},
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
	if m2.SHA256 != m.SHA256 || len(got) != len(in) {
		t.Fatalf("loaded manifest/count mismatch")
	}
	for k, want := range in {
		g, ok := got[k]
		if !ok {
			t.Fatalf("missing tensor %q", k)
		}
		if len(g.Data) != len(want.Data) {
			t.Fatalf("tensor %q len=%d, want %d", k, len(g.Data), len(want.Data))
		}
		for i := range want.Data {
			if math.Float32bits(g.Data[i]) != math.Float32bits(want.Data[i]) {
				t.Errorf("tensor %q[%d] = %v, want %v", k, i, g.Data[i], want.Data[i])
			}
		}
	}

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
	script := "/Users/tmc/tmp/swe-pretrain/20261207-gb10/ckpt_convert.py"
	if _, err := os.Stat(script); err != nil {
		t.Skipf("ckpt_convert.py not present: %v", err)
	}

	dir := t.TempDir()
	goDir := filepath.Join(dir, "go_ckpt")
	ptPath := filepath.Join(dir, "model.pt")
	rtDir := filepath.Join(dir, "py_ckpt")

	in := map[string]Float32Tensor{
		"embed.weight":           {Shape: []int{4, 2}, Data: []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8}},
		"layers.0.q_proj.weight": {Shape: []int{2, 2}, Data: []float32{1.0, 2.0, 3.0, 4.0}},
		"norm":                   {Shape: []int{2}, Data: []float32{1.0, 1.5}},
	}
	if _, err := SaveFloat32(goDir, "weights.bin", in, map[string]any{"seed": 0}); err != nil {
		t.Fatalf("SaveFloat32: %v", err)
	}

	cmd1 := exec.Command("python3", script, "to-pt", "--in", goDir, "--out", ptPath)
	if out, err := cmd1.CombinedOutput(); err != nil {
		if strings.Contains(string(out), "No module named 'torch'") {
			t.Skipf("torch not installed: %s", out)
		}
		t.Fatalf("to-pt failed: %v\n%s", err, out)
	}

	cmd2 := exec.Command("python3", script, "from-pt", "--in", ptPath, "--out", rtDir)
	if out, err := cmd2.CombinedOutput(); err != nil {
		t.Fatalf("from-pt failed: %v\n%s", err, out)
	}

	got, _, err := LoadFloat32(rtDir)
	if err != nil {
		t.Fatalf("LoadFloat32(rtDir): %v", err)
	}
	for k, want := range in {
		g, ok := got[k]
		if !ok {
			t.Fatalf("missing tensor %q after PyTorch roundtrip", k)
		}
		for i := range want.Data {
			if math.Float32bits(g.Data[i]) != math.Float32bits(want.Data[i]) {
				t.Errorf("tensor %q[%d] = %v, want %v", k, i, g.Data[i], want.Data[i])
			}
		}
	}
}
