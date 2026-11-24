package cudatest

import (
	"errors"
	"testing"
)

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

func TestDeviceArchFrom(t *testing.T) {
	errQuery := errors.New("no driver")
	tests := []struct {
		name         string
		major, minor int
		err          error
		want         string
		wantErr      bool
	}{
		// Logical device 0 is a GB300 even when nvidia-smi lists a
		// GB10 (12.1) first: only the driver's answer is used.
		{"device 0 is sm_103a", 10, 3, nil, "sm_103a", false},
		{"device 0 is sm_121a", 12, 1, nil, "sm_121a", false},
		{"query error fails closed", 0, 0, errQuery, "", true},
		{"zero capability fails closed", 0, 0, nil, "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := deviceArchFrom(func() (int, int, error) { return tt.major, tt.minor, tt.err })
			if (err != nil) != tt.wantErr || got != tt.want {
				t.Errorf("deviceArchFrom = %q, %v; want %q, error %v", got, err, tt.want, tt.wantErr)
			}
			if tt.err != nil && !errors.Is(err, tt.err) {
				t.Errorf("error %v does not wrap %v", err, tt.err)
			}
		})
	}
}
