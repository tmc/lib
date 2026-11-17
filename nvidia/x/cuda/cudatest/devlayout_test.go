package cudatest_test

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestVerifyDeviceLayout(t *testing.T) {
	src, err := os.ReadFile("../kernel/testdata/all.devlayout")
	if err != nil {
		t.Fatal(err)
	}
	spec, err := kernel.ParseLayout("all.devlayout", src)
	if err != nil {
		t.Fatal(err)
	}
	dev := cudatest.Require(t)
	if err := cudatest.VerifyDeviceLayout(dev, spec, spec.Header()); err != nil {
		t.Fatalf("spec header: %v", err)
	}
	tests := []struct {
		name, old, new, want string
	}{
		{"swap", "    unsigned short grid[2][3];\n\n    unsigned int pad;", "    unsigned int pad;\n\n    unsigned short grid[2][3];",
			"offsetof(outer_t, pad) = 48 on device, spec says 60"},
		{"narrow", "    short shrt;", "    signed char shrt;",
			"sizeof(outer_t::shrt) = 1 on device, spec says 2"},
		{"reorder", "    unsigned char a;\n    double b;", "    double b;\n    unsigned char a;",
			"offsetof(inner_t, a) = 8 on device, spec says 0"},
		{"grow", "    unsigned long long last;", "    unsigned long long last;\n    int extra;",
			"outer_t: size differs from all.devlayout"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := spec.Header()
			if !strings.Contains(h, tt.old) {
				t.Fatalf("header has no %q", tt.old)
			}
			h = strings.Replace(h, tt.old, tt.new, 1)
			err := cudatest.VerifyDeviceLayout(dev, spec, h)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("VerifyDeviceLayout(planted %s) = %v, want error containing %q", tt.name, err, tt.want)
			}
		})
	}
}
