package nvrtcx

import (
	"slices"
	"testing"
)

func TestNativeTarget(t *testing.T) {
	tests := []struct {
		major, minor int
		want         string
	}{
		{7, 5, "sm_75"},
		{8, 0, "sm_80"},
		{8, 6, "sm_86"},
		{8, 9, "sm_89"},
		{9, 0, "sm_90a"},
		{10, 0, "sm_100a"},
		{10, 3, "sm_103a"},
		{12, 0, "sm_120a"},
		{12, 1, "sm_121a"},
	}
	for _, tt := range tests {
		if got := NativeTarget(tt.major, tt.minor); got != tt.want {
			t.Errorf("NativeTarget(%d, %d) = %q, want %q", tt.major, tt.minor, got, tt.want)
		}
		var o options
		deviceArch(tt.major, tt.minor)(&o)
		if flag := "--gpu-architecture=" + tt.want; o.err != nil || !o.physicalArch || !slices.Contains(o.flags, flag) {
			t.Errorf("deviceArch(%d, %d): flags %q, err %v, want %q", tt.major, tt.minor, o.flags, o.err, flag)
		}
	}
	var o options
	deviceArch(0, 0)(&o)
	if o.err == nil {
		t.Error("deviceArch(0, 0) accepted an invalid architecture")
	}
}
