package egservecmd

import (
	"strings"
	"testing"
)

// TestKernelStreamCostConfigDevice checks that a named device is costed by
// its own ceiling and must be of the served architecture.
func TestKernelStreamCostConfigDevice(t *testing.T) {
	tests := []struct {
		device, arch string
		wantGBps     float64
		wantErr      string
	}{
		{"NVIDIA L4", "sm_89", 261.6, ""},
		{"NVIDIA H200", "sm_90a", 2740.48, ""},
		{"", "sm_121a", 239.6, ""},
		{"NVIDIA L4", "sm_90a", 0, "not sm_90a"},
		{"NVIDIA L40S", "sm_89", 0, "no measured ceiling"},
	}
	for _, tt := range tests {
		c, err := kernelStreamCostConfig(tt.device, tt.arch)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("kernelStreamCostConfig(%q, %q) = %v GB/s, %v; want error containing %q", tt.device, tt.arch, c.Ceiling.PeakMemoryGBps, err, tt.wantErr)
			}
			continue
		}
		if err != nil || c.Ceiling.PeakMemoryGBps != tt.wantGBps {
			t.Errorf("kernelStreamCostConfig(%q, %q) = %v GB/s, %v; want %v", tt.device, tt.arch, c.Ceiling.PeakMemoryGBps, err, tt.wantGBps)
		}
	}
}
