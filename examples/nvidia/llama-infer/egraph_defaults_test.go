package main

import (
	"strings"
	"testing"
)

// TestAutonomousDecodeEngineDefaults checks that the engine refuses a
// config without a target, and one with a PGO cache but without the
// device's driver and CUDA versions, rather than assuming another
// device's.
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
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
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
