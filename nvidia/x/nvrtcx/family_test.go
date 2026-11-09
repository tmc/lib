package nvrtcx

import (
	"slices"
	"testing"
)

func TestWithFamilyArch(t *testing.T) {
	for _, tc := range []struct {
		major, minor int
		want         string
	}{{10, 0, "--gpu-architecture=sm_100f"}, {12, 0, "--gpu-architecture=sm_120f"}, {12, 1, "--gpu-architecture=sm_121f"}} {
		var o options
		WithFamilyArch(tc.major, tc.minor)(&o)
		if o.err != nil || !o.physicalArch || !slices.Contains(o.flags, tc.want) {
			t.Fatalf("options: %+v", o)
		}
	}
	var o options
	WithFamilyArch(0, 0)(&o)
	if o.err == nil {
		t.Fatal("accepted invalid architecture")
	}
}
