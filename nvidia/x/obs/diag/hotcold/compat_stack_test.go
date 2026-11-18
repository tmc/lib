package hotcold_test

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// The CUDA forward-compatibility stack (the CUDA 13.5 compat libcuda 620
// over kernel module 580 on the GB10) fails cuModuleLoadData on the patched
// (cold) images with CUDA_ERROR_UNKNOWN, while it loads the unpatched hot
// image of the same cubin. The system libcuda 580 loads both. Only that
// failure, on that stack, skips TestDeviceDifferential.

var kernelModuleVersion = regexp.MustCompile(`Kernel Module\b.*?\s(\d+(?:\.\d+)+)\s`)

// A driverStack is the user-mode libcuda a process has mapped and the
// kernel module it runs on. Fields are empty when not found.
type driverStack struct {
	path   string // the mapped libcuda.so.VERSION
	user   string // VERSION
	kernel string // from /proc/driver/nvidia/version
}

// parseDriverStack reads a driverStack from /proc/self/maps content and
// /proc/driver/nvidia/version content.
func parseDriverStack(maps, moduleVersion string) driverStack {
	var s driverStack
	for line := range strings.Lines(maps) {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		if v, ok := strings.CutPrefix(filepath.Base(f[len(f)-1]), "libcuda.so."); ok && strings.Count(v, ".") >= 1 {
			s.path, s.user = f[len(f)-1], v
			break
		}
	}
	if m := kernelModuleVersion.FindStringSubmatch(moduleVersion); m != nil {
		s.kernel = m[1]
	}
	return s
}

// compat reports whether s is a forward-compatibility stack: a user-mode
// libcuda newer than the kernel module.
func (s driverStack) compat() bool {
	return s.user != "" && s.kernel != "" && compareVersions(s.user, s.kernel) > 0
}

// compareVersions compares dotted numeric versions field by field.
func compareVersions(a, b string) int {
	as, bs := strings.Split(a, "."), strings.Split(b, ".")
	for i := range max(len(as), len(bs)) {
		var x, y int
		if i < len(as) {
			x, _ = strconv.Atoi(as[i])
		}
		if i < len(bs) {
			y, _ = strconv.Atoi(bs[i])
		}
		if x != y {
			return x - y
		}
	}
	return 0
}

// compatLoadFailure reports whether err, returned by loading a patched
// image, is cuModuleLoadData's CUDA_ERROR_UNKNOWN on a compat stack s.
func compatLoadFailure(err error, s driverStack) bool {
	var ce *driver.CallError
	return s.compat() && errors.As(err, &ce) && ce.Func == "cuModuleLoadData" && ce.Result == driver.ErrUnknown
}

// liveDriverStack returns the driver stack of this process, which must
// have loaded libcuda. It fails t if either version is missing.
func liveDriverStack(t *testing.T) driverStack {
	t.Helper()
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		t.Fatalf("read process mappings: %v", err)
	}
	module, err := os.ReadFile("/proc/driver/nvidia/version")
	if err != nil {
		t.Fatalf("read kernel module version: %v", err)
	}
	s := parseDriverStack(string(maps), string(module))
	if s.user == "" || s.kernel == "" {
		t.Fatalf("CUDA driver versions not found: libcuda %q, kernel module %q", s.user, s.kernel)
	}
	return s
}

func TestCompatLoadFailure(t *testing.T) {
	compat := driverStack{"/usr/local/cuda-13.5/compat/libcuda.so.620.70.06", "620.70.06", "580.173.02"}
	system := driverStack{"/usr/lib/aarch64-linux-gnu/libcuda.so.580.173.02", "580.173.02", "580.173.02"}
	load := func(r driver.Result) error {
		return fmt.Errorf("cuda: load module: %w", &driver.CallError{Func: "cuModuleLoadData", Result: r})
	}
	for _, tt := range []struct {
		name  string
		err   error
		stack driverStack
		want  bool
	}{
		{"compat load unknown", load(driver.ErrUnknown), compat, true},
		{"system load unknown", load(driver.ErrUnknown), system, false},
		{"compat load other result", load(driver.ErrInvalidImage), compat, false},
		{"compat other call unknown", &driver.CallError{Func: "cuModuleGetFunction", Result: driver.ErrUnknown}, compat, false},
		{"compat plain error", errors.New("cuModuleLoadData: CUDA_ERROR_UNKNOWN"), compat, false},
		{"no versions", load(driver.ErrUnknown), driverStack{}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := compatLoadFailure(tt.err, tt.stack); got != tt.want {
				t.Errorf("compatLoadFailure = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestParseDriverStack(t *testing.T) {
	const module = "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.173.02  Release Build  (builder@host)  Tue Jun 23 08:34:19 UTC 2026\nGCC version:  gcc version 13.3.0\n"
	mapping := func(path string) string {
		return "ffff8a000000-ffff8c000000 r-xp 00000000 103:02 1234567                   " + path + "\n"
	}
	other := mapping("/usr/lib/aarch64-linux-gnu/libc.so.6")
	for _, tt := range []struct {
		name         string
		maps, module string
		user, kernel string
		compat       bool
	}{
		{"compat", other + mapping("/usr/local/cuda-13.5/compat/libcuda.so.620.70.06"), module, "620.70.06", "580.173.02", true},
		{"system", other + mapping("/usr/lib/aarch64-linux-gnu/libcuda.so.580.173.02"), module, "580.173.02", "580.173.02", false},
		{"older libcuda", mapping("/opt/libcuda.so.575.10"), module, "575.10", "580.173.02", false},
		{"newer patch", mapping("/opt/libcuda.so.580.173.10"), module, "580.173.10", "580.173.02", true},
		{"no libcuda", other, module, "", "580.173.02", false},
		{"symlink name only", mapping("/usr/lib/libcuda.so.1"), module, "", "580.173.02", false},
		{"no module", mapping("/opt/libcuda.so.620.70.06"), "", "620.70.06", "", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := parseDriverStack(tt.maps, tt.module)
			if s.user != tt.user || s.kernel != tt.kernel || s.compat() != tt.compat {
				t.Errorf("parseDriverStack = %q, %q, compat %v; want %q, %q, %v", s.user, s.kernel, s.compat(), tt.user, tt.kernel, tt.compat)
			}
		})
	}
}

// TestDriverStackLive checks the detection on this process's real driver
// against an independent fact: the forward-compatibility libcuda is
// installed under a compat directory (cuda-X/compat), the system one is
// not. On the system stack the detection must not report compat, so
// TestDeviceDifferential cannot skip there.
func TestDriverStackLive(t *testing.T) {
	cudatest.Require(t)
	s := liveDriverStack(t)
	inCompatDir := strings.Contains(s.path, "/compat/")
	t.Logf("libcuda %s (%s), kernel module %s: compat %v", s.user, s.path, s.kernel, s.compat())
	if s.compat() != inCompatDir {
		t.Errorf("detection says compat %v, but libcuda is mapped from %s", s.compat(), s.path)
	}
}
