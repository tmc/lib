//go:build nvjitlink_physical

package nvjitlink_test

import (
	"bytes"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvjitlink"
	cudaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"math"
	"os"
	"runtime"
	"testing"
	"unsafe"
)

// TestCompilePTX95AndRun is the explicit sm_121a qualification gate. Unlike
// generic physical probes it fails, rather than skips, when prerequisites are
// missing. Run only under the host coordinator's GPU lease.
func TestCompilePTX95AndRun(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	major, minor, err := nvjitlink.Version()
	check(err)
	t.Logf("nvJitLink %d.%d path=%s", major, minor, nvjitlink.Path())
	if major != 13 || minor < 5 {
		t.Fatalf("need nvJitLink 13.5+, got %d.%d", major, minor)
	}
	const ptx = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry sin_probe(.param .u64 output) {
 .reg .b64 %rd;
 .reg .f32 %f;
 ld.param.u64 %rd, [output];
 mov.f32 %f, 0f3E800000;
 sin.approx.2pi.ftz.f32 %f, %f;
 st.global.f32 [%rd], %f;
 ret;
}`
	parsed, err := cudaptx.ParseString(ptx)
	check(err)
	check(parsed.AuditArchitecture(""))
	check(parsed.AuditVersion(""))
	cubin, info, err := nvjitlink.CompilePTX([]byte(ptx), "sm_121a")
	check(err)
	t.Log(info)
	if !bytes.HasPrefix(cubin, []byte("\x7fELF")) {
		t.Fatal("not an ELF cubin")
	}
	check(driver.Init(0))
	dev, err := driver.DeviceGet(0)
	check(err)
	ctx, err := dev.PrimaryCtxRetain()
	check(err)
	defer func() { check(dev.PrimaryCtxRelease()) }()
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
	t.Logf("PTX9.5 -> %d-byte sm_121a cubin; kernel output=%g", len(cubin), got)
}
