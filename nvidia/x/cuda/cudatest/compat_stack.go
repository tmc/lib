package cudatest

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// The CUDA forward-compatibility package (cuda-X/compat) installs a
// user-mode libcuda newer than the kernel module it runs on, such as the
// CUDA 13.5 compat libcuda 620 over kernel module 580 on the GB10. Some
// driver calls behave differently there than on the system libcuda of the
// same release as the module: cuModuleLoadData fails some images with
// CUDA_ERROR_UNKNOWN, and cuMemHostRegister refuses read-only file
// mappings with CUDA_ERROR_INVALID_VALUE.

var kernelModuleVersion = regexp.MustCompile(`Kernel Module\b.*?\s(\d+(?:\.\d+)+)\s`)

// A DriverStack is the user-mode libcuda a process has mapped and the
// kernel module it runs on. Fields are empty when not found.
type DriverStack struct {
	Path   string // the mapped libcuda.so.VERSION
	User   string // VERSION
	Kernel string // from /proc/driver/nvidia/version
}

// ParseDriverStack reads a DriverStack from /proc/self/maps content and
// /proc/driver/nvidia/version content.
func ParseDriverStack(maps, moduleVersion string) DriverStack {
	var s DriverStack
	for line := range strings.Lines(maps) {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		if v, ok := strings.CutPrefix(filepath.Base(f[len(f)-1]), "libcuda.so."); ok && strings.Count(v, ".") >= 1 {
			s.Path, s.User = f[len(f)-1], v
			break
		}
	}
	if m := kernelModuleVersion.FindStringSubmatch(moduleVersion); m != nil {
		s.Kernel = m[1]
	}
	return s
}

// Compat reports whether s is a forward-compatibility stack: a user-mode
// libcuda newer than the kernel module.
func (s DriverStack) Compat() bool {
	return s.User != "" && s.Kernel != "" && compareVersions(s.User, s.Kernel) > 0
}

// CompatLoadFailure reports whether err is cuModuleLoadData's
// CUDA_ERROR_UNKNOWN on a forward-compatibility stack s.
func (s DriverStack) CompatLoadFailure(err error) bool {
	var ce *driver.CallError
	return s.Compat() && errors.As(err, &ce) && ce.Func == "cuModuleLoadData" && ce.Result == driver.ErrUnknown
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

// LiveDriverStack returns the driver stack of this process, which must
// have loaded libcuda. It fails t if either version is missing.
func LiveDriverStack(t testing.TB) DriverStack {
	t.Helper()
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		t.Fatalf("read process mappings: %v", err)
	}
	module, err := os.ReadFile("/proc/driver/nvidia/version")
	if err != nil {
		t.Fatalf("read kernel module version: %v", err)
	}
	s := ParseDriverStack(string(maps), string(module))
	if s.User == "" || s.Kernel == "" {
		t.Fatalf("CUDA driver versions not found: libcuda %q, kernel module %q", s.User, s.Kernel)
	}
	return s
}

// SkipOnCompatStack skips t, naming both versions and why, when this
// process runs a forward-compatibility stack. Call it after the driver is
// loaded.
func SkipOnCompatStack(t testing.TB, why string) {
	t.Helper()
	s := LiveDriverStack(t)
	if s.Compat() {
		t.Skipf("CUDA compat stack: user-mode libcuda %s is newer than kernel module %s; %s", s.User, s.Kernel, why)
	}
	t.Logf("CUDA driver: libcuda %s, kernel module %s", s.User, s.Kernel)
}

// SkipOnCompatLoadFailure skips t when err, returned by loading the
// module image named name, is the CompatLoadFailure of this process's
// driver stack. Otherwise it returns, and the caller handles err.
func SkipOnCompatLoadFailure(t testing.TB, err error, name string) {
	t.Helper()
	if s := LiveDriverStack(t); s.CompatLoadFailure(err) {
		t.Skipf("CUDA compat stack: libcuda %s on kernel module %s fails to load %s: %v", s.User, s.Kernel, name, err)
	}
}
