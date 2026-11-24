package cudatest

import "testing"

func TestArchFromComputeCap(t *testing.T) {
	for _, tt := range []struct{ cc, want string }{
		{"12.1", "sm_121a"},
		{"10.3", "sm_103a"},
		{"10.0", "sm_100a"},
		{"9.0", "sm_90a"},
		{" 8.9\n", "sm_89"},
		{"", ""},
		{"x.1", ""},
		{"12", ""},
	} {
		if got := ArchFromComputeCap(tt.cc); got != tt.want {
			t.Errorf("ArchFromComputeCap(%q) = %q, want %q", tt.cc, got, tt.want)
		}
	}
}
