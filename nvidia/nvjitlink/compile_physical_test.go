//go:build nvjitlink_physical

package nvjitlink_test

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
)

// TestCompilePTX95AndRun is the PTX 9.5 qualification gate. When no explicit
// library override is set, it prefers an installed CUDA 13.5+ libnvJitLink.
// If only an older nvJitLink is available, it skips unless
// NVJITLINK_REQUIRE_135=1 is set.
func TestCompilePTX95AndRun(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, _ := cudatest.RequireOwned(t.Context(), t)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	sm, err := dev.SM()
	check(err)
	target := sm.ArchAccelerated().Target()

	loadOverride(t)
	hasOverride := os.Getenv("NVJITLINK_LIB") != "" ||
		os.Getenv("NVJITLINK_LIB_PATH") != "" ||
		os.Getenv("CUDA_HOME") != "" ||
		os.Getenv("CUDA_PATH") != ""
	if !hasOverride && !nvjitlink.Loaded() {
		if path := findNVJitLink135(); path != "" {
			if err := nvjitlink.Load(path); err == nil {
				t.Cleanup(func() { _ = nvjitlink.Close() })
			}
		}
	}

	major, minor, err := nvjitlink.Version()
	check(err)
	if !hasOverride && (major < 13 || (major == 13 && minor < 5)) {
		if path := findNVJitLink135(); path != "" && path != nvjitlink.Path() {
			if err := nvjitlink.Close(); err == nil {
				if err := nvjitlink.Load(path); err == nil {
					t.Cleanup(func() { _ = nvjitlink.Close() })
					if maj, min, err := nvjitlink.Version(); err == nil {
						major, minor = maj, min
					}
				}
			}
		}
	}
	t.Logf("nvJitLink %d.%d path=%s target=%s", major, minor, nvjitlink.Path(), target)
	if major < 13 || (major == 13 && minor < 5) {
		if os.Getenv("NVJITLINK_REQUIRE_135") == "1" {
			t.Fatalf("need nvJitLink 13.5+, got %d.%d", major, minor)
		}
		t.Skipf("native qualification pending: need nvJitLink 13.5+, got %d.%d", major, minor)
	}
	ptx := fmt.Sprintf(`.version 9.5
.target %s
.address_size 64
.visible .entry sin_probe(.param .u64 output) {
 .reg .b64 %%rd;
 .reg .f32 %%f;
 ld.param.u64 %%rd, [output];
 mov.f32 %%f, 0f3E800000;
 sin.approx.2pi.ftz.f32 %%f, %%f;
 st.global.f32 [%%rd], %%f;
 ret;
}`, target)
	parsed, err := cudaptx.ParseString(ptx)
	check(err)
	check(parsed.AuditArchitecture(""))
	check(parsed.AuditVersion(""))
	cubin, info, err := nvjitlink.CompilePTX([]byte(ptx), target)
	check(err)
	t.Log(info)
	if !bytes.HasPrefix(cubin, []byte("\x7fELF")) {
		t.Fatal("not an ELF cubin")
	}
	rawDev := dev.Raw()
	ctx, err := rawDev.PrimaryCtxRetain()
	check(err)
	defer func() { check(rawDev.PrimaryCtxRelease()) }()
	check(ctx.SetCurrent())
	mod, err := driver.ModuleLoadData(cubin)
	check(err)
	defer func() { check(mod.Close()) }()
	fn, err := mod.Function("sin_probe")
	check(err)
	out, err := driver.MemAllocBytes(4)
	check(err)
	defer func() { check(out.Free()) }()
	got := float32(-99)
	check(out.CopyFromHostPtr(unsafe.Pointer(&got), 4))
	check(fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: 1, Y: 1, Z: 1}, 0, 0, []unsafe.Pointer{unsafe.Pointer(&out)}))
	check(driver.CtxSynchronize())
	check(out.CopyToHostPtr(unsafe.Pointer(&got), 4))
	want := 1.0
	if os.Getenv("NVJITLINK_PTX95_MUTANT") == "expected" {
		want = 0
	}
	if math.Abs(float64(got)-want) > 1e-5 {
		t.Fatalf("sin(2*pi*0.25)=%g want %g", got, want)
	}
	t.Logf("PTX9.5 -> %d-byte %s cubin; kernel output=%g", len(cubin), target, got)
}

// findNVJitLink135 searches /usr/local/cuda-* for an installed CUDA 13.5+
// libnvJitLink.so.13, preferring the newest toolkit version.
func findNVJitLink135() string {
	dirs, err := filepath.Glob("/usr/local/cuda-*")
	if err != nil || len(dirs) == 0 {
		return ""
	}
	type candidate struct {
		dir string
		ver []int
	}
	var cands []candidate
	for _, dir := range dirs {
		ver := parseToolkitVersion(filepath.Base(dir))
		if len(ver) < 2 {
			continue
		}
		if ver[0] < 13 || (ver[0] == 13 && ver[1] < 5) {
			continue
		}
		cands = append(cands, candidate{dir: dir, ver: ver})
	}
	sort.Slice(cands, func(i, j int) bool {
		a, b := cands[i].ver, cands[j].ver
		for k := 0; k < len(a) && k < len(b); k++ {
			if a[k] != b[k] {
				return a[k] > b[k]
			}
		}
		return len(a) > len(b)
	})
	libDirs := []string{"lib64", "targets/x86_64-linux/lib", "targets/sbsa-linux/lib"}
	for _, c := range cands {
		for _, sub := range libDirs {
			path := filepath.Join(c.dir, sub, "libnvJitLink.so.13")
			if info, err := os.Stat(path); err == nil && !info.IsDir() {
				return path
			}
		}
	}
	return ""
}

func parseToolkitVersion(base string) []int {
	if !strings.HasPrefix(base, "cuda-") {
		return nil
	}
	var ver []int
	for _, part := range strings.Split(strings.TrimPrefix(base, "cuda-"), ".") {
		if part == "" || strings.Trim(part, "0123456789") != "" {
			return nil
		}
		n, err := strconv.Atoi(part)
		if err != nil || n < 0 {
			return nil
		}
		ver = append(ver, n)
	}
	return ver
}
