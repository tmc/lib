package advise

import (
	"encoding/hex"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"os"
	"strings"
	"testing"
)

func TestTargetSupports(t *testing.T) {
	tests := []struct {
		arch                 string
		tcgen05, wgmma, mxf4 bool
	}{
		{"sm_80", false, false, false},
		{"sm_86", false, false, false},
		{"sm_89", false, false, false},
		{"sm_90", false, true, false},
		{"sm_90a", false, true, false},
		{"sm_100", true, false, false},
		{"sm_100a", true, false, false},
		{"sm_103a", true, false, false},
		{"sm_110a", true, false, false},
		{"sm_120a", false, false, true},
		{"sm_121a", false, false, true},
		{"", false, false, false},
	}
	for _, tt := range tests {
		got := [3]bool{targetSupports(tt.arch, "tcgen05"), targetSupports(tt.arch, "wgmma"), targetSupports(tt.arch, "mmasyncmxf4")}
		if want := [3]bool{tt.tcgen05, tt.wgmma, tt.mxf4}; got != want {
			t.Errorf("%q: tcgen05, wgmma, mxf4 = %v, want %v", tt.arch, got, want)
		}
	}
}

// TestParseArchFromCaptureCubin reads the architecture from a captured
// cubin's ELF header, both the capture's own and a module's.
func TestParseArchFromCaptureCubin(t *testing.T) {
	cubin := func(name string) []byte {
		raw, err := os.ReadFile("../../../host/elf/testdata/cuobjdump/" + name + ".cubin.hex")
		if err != nil {
			t.Fatal(err)
		}
		b, err := hex.DecodeString(strings.TrimSpace(string(raw)))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	tests := []struct {
		name string
		cap  *obsprofcore.Capture
		want string
	}{
		{"capture cubin", &obsprofcore.Capture{Files: map[string][]byte{"kernels.cubin": cubin("reqntid_sm121a")}}, "sm_121"},
		{"module cubin", &obsprofcore.Capture{
			Files:   map[string][]byte{"m1.cubin": cubin("kernels_sm90a")},
			Modules: []obsprofcore.Module{{ID: "m1", Code: obsprofcore.CodeFiles{CUBIN: "m1.cubin"}}},
		}, "sm_90"},
		{"not a cubin", &obsprofcore.Capture{Files: map[string][]byte{"kernels.cubin": []byte("not an elf image, but long enough to hold a header....")}}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := parseArchFromCapture(tt.cap); got != tt.want {
				t.Errorf("parseArchFromCapture = %q, want %q", got, tt.want)
			}
		})
	}
}
