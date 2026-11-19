package cudatest_test

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

const nvidiaVersion = "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.173.02  Release Build  (builder@host)  Tue Jun 23 08:34:19 UTC 2026\nGCC version:  gcc version 13.3.0\n"

func mapping(path string) string {
	return "ffff8a000000-ffff8c000000 r-xp 00000000 103:02 1234567                   " + path + "\n"
}

func TestParseDriverStack(t *testing.T) {
	other := mapping("/usr/lib/aarch64-linux-gnu/libc.so.6")
	for _, tt := range []struct {
		name         string
		maps, module string
		user, kernel string
		compat       bool
	}{
		{"compat", other + mapping("/usr/local/cuda-13.5/compat/libcuda.so.620.70.06"), nvidiaVersion, "620.70.06", "580.173.02", true},
		{"system", other + mapping("/usr/lib/aarch64-linux-gnu/libcuda.so.580.173.02"), nvidiaVersion, "580.173.02", "580.173.02", false},
		{"older libcuda", mapping("/opt/libcuda.so.575.10"), nvidiaVersion, "575.10", "580.173.02", false},
		{"newer patch", mapping("/opt/libcuda.so.580.173.10"), nvidiaVersion, "580.173.10", "580.173.02", true},
		{"no libcuda", other, nvidiaVersion, "", "580.173.02", false},
		{"symlink name only", mapping("/usr/lib/libcuda.so.1"), nvidiaVersion, "", "580.173.02", false},
		{"no module", mapping("/opt/libcuda.so.620.70.06"), "", "620.70.06", "", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := cudatest.ParseDriverStack(tt.maps, tt.module)
			if s.User != tt.user || s.Kernel != tt.kernel || s.Compat() != tt.compat {
				t.Errorf("ParseDriverStack = %q, %q, compat %v; want %q, %q, %v", s.User, s.Kernel, s.Compat(), tt.user, tt.kernel, tt.compat)
			}
		})
	}
}

func TestCompatLoadFailure(t *testing.T) {
	compat := cudatest.ParseDriverStack(mapping("/usr/local/cuda-13.5/compat/libcuda.so.620.70.06"), nvidiaVersion)
	system := cudatest.ParseDriverStack(mapping("/usr/lib/aarch64-linux-gnu/libcuda.so.580.173.02"), nvidiaVersion)
	load := func(r driver.Result) error {
		return fmt.Errorf("cuda: load module: %w", &driver.CallError{Func: "cuModuleLoadData", Result: r})
	}
	for _, tt := range []struct {
		name  string
		err   error
		stack cudatest.DriverStack
		want  bool
	}{
		{"compat load unknown", load(driver.ErrUnknown), compat, true},
		{"system load unknown", load(driver.ErrUnknown), system, false},
		{"compat load other result", load(driver.ErrInvalidImage), compat, false},
		{"compat other call unknown", &driver.CallError{Func: "cuModuleGetFunction", Result: driver.ErrUnknown}, compat, false},
		{"compat plain error", errors.New("cuModuleLoadData: CUDA_ERROR_UNKNOWN"), compat, false},
		{"compat nil error", nil, compat, false},
		{"no versions", load(driver.ErrUnknown), cudatest.DriverStack{}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.stack.CompatLoadFailure(tt.err); got != tt.want {
				t.Errorf("CompatLoadFailure = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestDriverStackLive checks the detection on this process's real driver
// against an independent fact: the forward-compatibility libcuda is
// installed under a compat directory (cuda-X/compat), the system one is
// not. On the system stack the detection must not report compat, so no
// caller's skip can fire there.
func TestDriverStackLive(t *testing.T) {
	cudatest.Require(t)
	s := cudatest.LiveDriverStack(t)
	inCompatDir := strings.Contains(s.Path, "/compat/")
	t.Logf("libcuda %s (%s), kernel module %s: compat %v", s.User, s.Path, s.Kernel, s.Compat())
	if s.Compat() != inCompatDir {
		t.Errorf("detection says compat %v, but libcuda is mapped from %s", s.Compat(), s.Path)
	}
}

func ExampleParseDriverStack() {
	maps := "ffff8a000000-ffff8c000000 r-xp 00000000 103:02 1234567 /usr/local/cuda-13.5/compat/libcuda.so.620.70.06\n"
	module := "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.173.02  Release Build  (builder@host)\n"
	s := cudatest.ParseDriverStack(maps, module)
	fmt.Println(s.User, s.Kernel, s.Compat())
	// Output: 620.70.06 580.173.02 true
}
