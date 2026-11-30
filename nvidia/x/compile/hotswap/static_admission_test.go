package hotswap

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestNativeStaticAdmission(t *testing.T) {
	const header = `.version 8.8
.target sm_90
.address_size 64
.entry entry() {
	.reg .b32 %r<8>;
	.reg .b64 %rd<2>;
	.shared .align 16 .b8 data[16];
`
	for _, tt := range []struct{ body, want string }{
		{"mul.lo.s32 %r3, %r1, %r2; cvt.s64.s32 %rd0, %r3; ld.global.u32 %r0, [%rd0]; ret;", "32-bit truncation"},
		{"st.global.v4.b32 [36], {%r0,%r1,%r2,%r3}; ret;", "16-byte alignment"},
		{"st.bulk.weak.shared::cta [data], 16, 0; ret;", "st.bulk schedule"},
		{"ret;", "invalid or changed native compilation"},
	} {
		c := &Compilation{Entry: "entry", PTX: header + tt.body + "\n}", loader: &NVRTCLoader{}}
		if err := admitLoad(c); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("admitLoad %s = %v, want %q", tt.body, err, tt.want)
		}
	}
}

func TestStaticBindingGrid(t *testing.T) {
	for _, point := range []kernel.Point{kernel.Bind, kernel.Swap} {
		ok := GraphLaunchConfig{Grid: driver.Dim3{X: 1<<31 - 1, Y: 65535, Z: 65535}}
		if err := checkBinding(point, Contract{Kernel: "test-grid"}, ok, nil); err != nil {
			t.Fatalf("%s: valid grid refused: %v", point, err)
		}
		for _, grid := range []driver.Dim3{{X: 1 << 31, Y: 1, Z: 1}, {X: 1, Y: 65536, Z: 1}, {X: 1, Y: 1, Z: 65536}} {
			bad := GraphLaunchConfig{Grid: grid}
			if err := checkBinding(point, Contract{Kernel: "test-grid"}, bad, nil); err == nil || !strings.Contains(err.Error(), "dimension") {
				t.Errorf("%s: grid %v = %v, want range refusal", point, grid, err)
			}
		}
	}
}

func TestNativeStaticAdmissionChecksAllModuleEntries(t *testing.T) {
	c := &Compilation{
		Entry: "first",
		PTX: `.entry first() { ret; }
.entry second() { .reg .b32 %r<4>; st.global.v4.b32 [36], {%r0,%r1,%r2,%r3}; ret; }`,
		loader: &NVRTCLoader{},
	}
	if err := admitLoadEntries(c, []string{"first", "second"}); err == nil || !strings.Contains(err.Error(), "static PTX: second:") {
		t.Fatalf("module admission = %v, want second entry refusal", err)
	}
}

// TestNativeStaticAdmissionCompiled is a CPU-only NVRTC test. It assembles
// real PTX and CUBIN but never constructs a device or loads a module.
func TestNativeStaticAdmissionCompiled(t *testing.T) {
	if os.Getenv("W24_STATIC_NVRTC") != "1" {
		t.Skip("set W24_STATIC_NVRTC=1 with the CUDA 13.5 compiler")
	}
	const src = `extern "C" __global__ void entry(float *out) { out[threadIdx.x] = 0; }`
	cm, err := nvrtc.CompileContext(t.Context(), src, nvrtc.WithPhysicalArchTarget("sm_121a"))
	if err != nil {
		t.Fatal(err)
	}
	c := &Compilation{Entry: "entry", entry: "entry", PTX: cm.PTX(), Key: cm.Key(), native: cm, loader: &NVRTCLoader{}}
	if err := admitLoad(c); err != nil {
		t.Fatalf("compiler-owned image: %v", err)
	}
	// Use different but well-formed PTX so that only compiler custody should
	// refuse it; source syntax and all modeled address checks still pass.
	c.PTX += "\n// different artifact"
	if err := admitLoad(c); err == nil || !strings.Contains(err.Error(), "changed native compilation") {
		t.Fatalf("altered PTX admitted with previous binary: %v", err)
	}
}
