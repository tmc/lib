package nvvm_test

import (
	"crypto/sha256"
	"github.com/tmc/lib/nvidia/driver"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	rawnvvm "github.com/tmc/lib/nvidia/nvvm"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvvm"
	"math"
	"os"
	"runtime"
	"testing"
	"unsafe"
)

// TestCompilerPipeline compiles and links NVVM IR through PTX and LTOIR.
// CUDA_COMPILER_EXECUTE=1 additionally executes both linked kernels on device 0.
func TestCompilerPipeline(t *testing.T) {
	if os.Getenv("CUDA_COMPILER_TEST") != "1" {
		t.Skip("CUDA_COMPILER_TEST=1 required")
	}
	arch := os.Getenv("CUDA_COMPILER_ARCH")
	libdevicePath := os.Getenv("CUDA_LIBDEVICE")
	if arch == "" || libdevicePath == "" {
		t.Fatal("CUDA_COMPILER_ARCH (for example 100) and CUDA_LIBDEVICE required")
	}
	// NVVM parses typed pointers below LLVM 17, which covers every CUDA 12
	// target and pre-Blackwell CUDA 13 targets, and opaque pointers above.
	irFile := "../../../nvvm/testdata/sin-typed.ll"
	if rawnvvm.Has("nvvmLLVMVersion") {
		llvm, err := rawnvvm.LLVMVersion("compute_" + arch)
		if err != nil {
			t.Fatal(err)
		}
		if llvm >= 17 {
			irFile = "../../../nvvm/testdata/sin.ll"
		}
	}
	ir, err := os.ReadFile(irFile)
	if err != nil {
		t.Fatal(err)
	}
	libdevice, err := os.ReadFile(libdevicePath)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := rawnvvm.Version()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("NVVM %d.%d path=%s arch=%s IR=%s SHA256=%x libdevice=%s SHA256=%x", major, minor, rawnvvm.Path(), arch, irFile, sha256.Sum256(ir), libdevicePath, sha256.Sum256(libdevice))
	inputs := []nvvm.Input{{Name: "sin.ll", Data: ir}, {Name: "libdevice", Data: libdevice, Lazy: true}}
	for _, lto := range []bool{false, true} {
		name := "ptx"
		options := []string{"-arch=compute_" + arch}
		if lto {
			name = "ltoir"
			options = append(options, "-gen-lto")
		}
		t.Run(name, func(t *testing.T) {
			r, err := nvvm.Compile(inputs, options...)
			if r != nil {
				t.Cleanup(func() {
					if err := r.Close(); err != nil {
						t.Error(err)
					}
				})
				t.Logf("compiler log: %s", r.Log)
			}
			if err != nil {
				t.Fatal(err)
			}
			data, kind := r.PTX, rawnvjitlink.InputPtx
			linkOptions := []string{"-arch=sm_" + arch}
			if lto {
				data, kind = r.LTOIR, rawnvjitlink.InputLtoir
				linkOptions = append(linkOptions, "-lto")
			}
			if len(data) == 0 {
				t.Fatal("empty compiler artifact")
			}
			t.Logf("artifact SHA256=%x", sha256.Sum256(data))
			linked, err := nvjitlink.Link([]nvjitlink.Input{{Name: name, Kind: kind, Data: data}}, linkOptions...)
			if linked != nil {
				t.Cleanup(func() {
					if err := linked.Close(); err != nil {
						t.Error(err)
					}
				})
				t.Logf("link logs: %s\n%s", linked.InfoLog, linked.ErrorLog)
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(linked.CUBIN) < 4 || string(linked.CUBIN[:4]) != "\x7fELF" {
				t.Fatal("no ELF CUBIN")
			}
			t.Logf("CUBIN SHA256=%x", sha256.Sum256(linked.CUBIN))
			if os.Getenv("CUDA_COMPILER_EXECUTE") == "1" {
				checkSineKernel(t, linked.CUBIN)
			}
		})
	}
	t.Run("invalid IR", func(t *testing.T) {
		r, err := nvvm.Compile([]nvvm.Input{{Name: "invalid", Data: []byte("not NVVM IR")}})
		if r != nil {
			t.Cleanup(func() {
				if err := r.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err == nil || r == nil || r.Log == "" {
			t.Fatalf("invalid IR: result=%+v error=%v", r, err)
		}
		t.Logf("expected failure: %v", err)
	})
}

func checkSineKernel(t *testing.T, cubin []byte) {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(driver.Init(0))
	dev, err := driver.DeviceGet(0)
	check(err)
	ctx, err := driver.NewContext(dev, 0)
	check(err)
	defer func() { check(ctx.Close()) }()
	module, err := driver.ModuleLoadData(cubin)
	check(err)
	runtime.KeepAlive(cubin)
	defer func() { check(module.Close()) }()
	fn, err := module.Function("sine")
	check(err)
	input := []float32{-3, -1, -0.25, 0, 0.25, 1, 3}
	got := make([]float32, len(input))
	bytes := uint(len(input) * 4)
	p, err := driver.MemAllocBytes(bytes)
	check(err)
	defer func() { check(p.Free()) }()
	check(p.CopyFromHostPtr(unsafe.Pointer(&input[0]), bytes))
	check(fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: uint32(len(input)), Y: 1, Z: 1}, 0, 0, []unsafe.Pointer{unsafe.Pointer(&p)}))
	check(driver.CtxSynchronize())
	check(p.CopyToHostPtr(unsafe.Pointer(&got[0]), bytes))
	for i, x := range input {
		want := math.Sin(float64(x))
		if math.IsNaN(float64(got[i])) || math.Abs(float64(got[i])-want) > 1e-6 {
			t.Fatalf("sine(%g)=%g want %g", x, got[i], want)
		}
	}
	t.Logf("executed linked sine kernel: %v", got)
}
