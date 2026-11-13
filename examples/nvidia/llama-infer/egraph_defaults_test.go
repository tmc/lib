package main

import (
	"path/filepath"
	"strings"
	"testing"
)

// TestAutonomousDecodeEngineDefaults checks that the engine refuses a
// config without a target, and one with a PGO cache but without the
// device's driver and CUDA versions, rather than assuming another
// device's, and that it does not name a product the config does not.
func TestAutonomousDecodeEngineDefaults(t *testing.T) {
	cfg := smsTestModel
	dir := t.TempDir()
	tests := []struct {
		name string
		cfg  AutonomousDecodeConfig
		want string // error substring, or "" for success
	}{
		{"no target", AutonomousDecodeConfig{DeviceSMs: 48}, "no target"},
		{"cache without versions", AutonomousDecodeConfig{Target: "sm_121a", DeviceSMs: 48, CacheDir: dir}, "driver and cuda versions"},
		{"cache without driver", AutonomousDecodeConfig{Target: "sm_121a", DeviceSMs: 48, CacheDir: dir, CUDAVersion: "13.0"}, "driver and cuda versions"},
		{"cache without cuda", AutonomousDecodeConfig{Target: "sm_121a", DeviceSMs: 48, CacheDir: dir, DriverVersion: "580.173.02"}, "driver and cuda versions"},
		{"cache", AutonomousDecodeConfig{Target: "sm_121a", DeviceSMs: 48, CacheDir: dir, DriverVersion: "580.173.02", CUDAVersion: "13.0"}, ""},
		{"no cache", AutonomousDecodeConfig{Target: "sm_121a", DeviceSMs: 48}, ""},
	}
	for _, tt := range tests {
		tt.cfg.Model, tt.cfg.QKVBias = &cfg, true
		e, err := NewAutonomousDecodeEngine(tt.cfg)
		if tt.want == "" {
			if err != nil {
				t.Errorf("%s: %v", tt.name, err)
			} else if e.Config.Target != "sm_121a" {
				t.Errorf("%s: target %q", tt.name, e.Config.Target)
			} else if e.Config.Device != "" {
				t.Errorf("%s: device %q, want none: the config names no product", tt.name, e.Config.Device)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
		}
	}
}

// TestLlamaBundleDefaults checks that a bundle export without an arch or
// without driver and CUDA versions is refused.
func TestLlamaBundleDefaults(t *testing.T) {
	cfg := smsTestModel
	base := LlamaAOTBundleConfig{
		Model: &cfg, QKVBias: true, LayerL: 0, LayerNext: 1, Buckets: []int{1},
		Arch: "sm_121a", DeviceSMs: 48, DriverVersion: "580.173.02", CUDAVersion: "13.0", WeightDigest: "defaults_test",
	}
	tests := []struct {
		name string
		edit func(*LlamaAOTBundleConfig)
		want string
	}{
		{"no arch", func(c *LlamaAOTBundleConfig) { c.Arch = "" }, "no arch"},
		{"no driver", func(c *LlamaAOTBundleConfig) { c.DriverVersion = "" }, "no driver or cuda version"},
		{"no cuda", func(c *LlamaAOTBundleConfig) { c.CUDAVersion = " " }, "no driver or cuda version"},
		{"target for arch", func(c *LlamaAOTBundleConfig) { c.Arch, c.Target = "", "sm_121a" }, ""},
	}
	for i, tt := range tests {
		c := base
		tt.edit(&c)
		m, err := BuildAndExportLlamaBundle(c, filepath.Join(t.TempDir(), "b.egbundle"))
		if tt.want == "" {
			if err != nil {
				t.Errorf("%s: %v", tt.name, err)
			} else if m.Arch != "sm_121a" || m.DriverVersion != "580.173.02" || m.CUDAVersion != "13.0" {
				t.Errorf("%s: manifest arch %q, driver %q, cuda %q", tt.name, m.Arch, m.DriverVersion, m.CUDAVersion)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%d %s: error %v, want %q", i, tt.name, err, tt.want)
		}
	}
}

func TestCUDAVersion(t *testing.T) {
	tests := []struct {
		v    int
		want string
	}{
		{13000, "13.0"},
		{12080, "12.8"},
		{12090, "12.9"},
	}
	for _, tt := range tests {
		if got := cudaVersion(tt.v); got != tt.want {
			t.Errorf("cudaVersion(%d) = %q, want %q", tt.v, got, tt.want)
		}
	}
}
