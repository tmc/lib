//go:build nvjitlink_physical

package nvjitlink_test

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
)

// TestCompilePTX95AndRun is the explicit PTX 9.5 qualification gate. Unlike
// generic physical probes it fails, rather than skips, when nvJitLink 13.5+ is
// missing once a GPU is admitted.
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

	major, minor, err := nvjitlink.Version()
	check(err)
	t.Logf("nvJitLink %d.%d path=%s target=%s", major, minor, nvjitlink.Path(), target)
	if major < 13 || (major == 13 && minor < 5) {
		t.Fatalf("need nvJitLink 13.5+, got %d.%d", major, minor)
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
