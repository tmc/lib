package streamceilingcmd

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag/streamread"
)

func TestParseSMs(t *testing.T) {
	for _, tt := range []struct {
		in   string
		want []int
		ok   bool
	}{
		{"8,16, 48", []int{8, 16, 48}, true},
		{"48", []int{48}, true},
		{"8,,16", nil, false},
		{"0", nil, false},
		{"x", nil, false},
	} {
		got, err := parseSMs(tt.in)
		if (err == nil) != tt.ok || !slices.Equal(got, tt.want) {
			t.Errorf("parseSMs(%q) = %v, %v, want %v ok %v", tt.in, got, err, tt.want, tt.ok)
		}
	}
}

func TestFileName(t *testing.T) {
	for _, tt := range []struct {
		host, device, want string
	}{
		{"gpu-host", "NVIDIA GB10", "gpu-host-nvidia-gb10-device.json"},
		{"l4vm", "NVIDIA  L4", "l4vm-nvidia-l4-device.json"},
		{"h", "NVIDIA A100-SXM4/40GB", "h-nvidia-a100-sxm4-40gb-device.json"},
	} {
		if got := fileName(streamread.Host{Name: tt.host, Device: tt.device}); got != tt.want {
			t.Errorf("fileName(%q, %q) = %q, want %q", tt.host, tt.device, got, tt.want)
		}
	}
}
