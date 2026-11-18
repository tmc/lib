package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

var kernelModuleVersion = regexp.MustCompile(`Kernel Module\b.*?\s(\d+(?:\.\d+)+)\s`)

// cudaCompatStack reports whether a process with the given /proc/self/maps
// content has loaded a user-mode CUDA driver (libcuda.so.VERSION) newer than
// the kernel module that /proc/driver/nvidia/version describes: the CUDA
// forward-compatibility package (cuda-X/compat) running on an older kernel
// driver. It returns both versions, empty when not found.
func cudaCompatStack(maps, moduleVersion string) (user, kernel string, compat bool) {
	for line := range strings.Lines(maps) {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		if v, ok := strings.CutPrefix(filepath.Base(f[len(f)-1]), "libcuda.so."); ok && strings.Count(v, ".") >= 1 {
			user = v
			break
		}
	}
	if m := kernelModuleVersion.FindStringSubmatch(moduleVersion); m != nil {
		kernel = m[1]
	}
	if user == "" || kernel == "" {
		return user, kernel, false
	}
	return user, kernel, compareVersions(user, kernel) > 0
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

// skipOnCUDACompatStack skips t, naming both versions, when this process
// runs the CUDA forward-compatibility libcuda on an older kernel module.
// Call it after the driver is loaded.
func skipOnCUDACompatStack(t *testing.T, why string) {
	t.Helper()
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		t.Fatalf("read process mappings: %v", err)
	}
	module, err := os.ReadFile("/proc/driver/nvidia/version")
	if err != nil {
		t.Fatalf("read kernel module version: %v", err)
	}
	user, kernel, compat := cudaCompatStack(string(maps), string(module))
	if user == "" || kernel == "" {
		t.Fatalf("CUDA driver versions not found: libcuda %q, kernel module %q", user, kernel)
	}
	if compat {
		t.Skipf("CUDA compat stack: user-mode libcuda %s is newer than kernel module %s; %s", user, kernel, why)
	}
	t.Logf("CUDA driver: libcuda %s, kernel module %s", user, kernel)
}

func TestCUDACompatStack(t *testing.T) {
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
			user, kernel, compat := cudaCompatStack(tt.maps, tt.module)
			if user != tt.user || kernel != tt.kernel || compat != tt.compat {
				t.Errorf("cudaCompatStack = %q, %q, %v; want %q, %q, %v", user, kernel, compat, tt.user, tt.kernel, tt.compat)
			}
		})
	}
}
