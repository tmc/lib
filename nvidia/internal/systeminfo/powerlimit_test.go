package systeminfo

import "testing"

// TestSOCPowerLimit checks that the GB10's power limit is given to a GB10
// only. GB200 and GH200 are unified-memory parts too, and were once given
// the GB10's 140 W.
func TestSOCPowerLimit(t *testing.T) {
	for _, tt := range []struct {
		name, arch string
		want       uint32
	}{
		{"NVIDIA GB10", "sm_121", 140000},
		{"NVIDIA GB10", "", 140000},
		{"", "sm_121a", 140000},
		{"NVIDIA GB200", "sm_100", 0},
		{"NVIDIA GH200", "sm_90", 0},
		{"NVIDIA L4", "sm_89", 0},
		{"", "", 0},
	} {
		if got := socPowerLimitMW(tt.name, tt.arch); got != tt.want {
			t.Errorf("socPowerLimitMW(%q, %q) = %d, want %d", tt.name, tt.arch, got, tt.want)
		}
		if tt.want != 0 && !IsUnifiedMemoryGPU(tt.name, tt.arch) {
			t.Errorf("%q %q has a SoC power limit but is not a unified-memory GPU", tt.name, tt.arch)
		}
	}
}
