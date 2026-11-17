package cudatest

import (
	"fmt"
	"testing"
)

func TestRequireNVRTCArch(t *testing.T) {
	RequireNVRTC(t)
	for _, tt := range []struct {
		major, minor int
		suffix       string
		want         bool
	}{
		{8, 0, "", true},
		{9, 0, "a", true},
		{9, 0, "z", false},
		{99, 9, "", false},
	} {
		target := fmt.Sprintf("sm_%d%d%s", tt.major, tt.minor, tt.suffix)
		ran := false
		t.Run(target, func(t *testing.T) {
			if got := RequireNVRTCArch(t, tt.major, tt.minor, tt.suffix); got != target {
				t.Errorf("RequireNVRTCArch = %q, want %q", got, target)
			}
			ran = true
		})
		if ran != tt.want {
			t.Errorf("%s: ran %v, want %v", target, ran, tt.want)
		}
	}
}
