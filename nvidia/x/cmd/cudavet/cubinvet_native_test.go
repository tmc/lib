package main

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

// TestThirdPartyCubinNative executes the public-source Triton (MIT) and
// CuTeDSL (BSD-3-Clause) sm_121a fixtures on a physical GPU under gpu-lock,
// checking that aligned launches and scalar 4-byte-offset controls compute
// exact sums while the unaligned 4-byte-offset launch of triton_add_vec4
// faults at LDG.E.128 (add_kernel+0x120).
func TestThirdPartyCubinNative(t *testing.T) {
	if os.Getenv("CUDA_CUBINVET_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDA_CUBINVET_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	cudatest.NVCC(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("native gate enabled but CUDA driver unavailable: %v", err)
	}
	if err := driver.Init(0); err != nil {
		t.Fatalf("cuInit failed with libcuda %q: %v", driver.Path(), err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	count, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatalf("DeviceGetCount: %v", err)
	}
	if count == 0 {
		t.Fatal("native gate enabled but CUDA driver reports 0 devices")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	maj, min, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	t.Logf("device %q sm_%d%d, CUDA driver API %d (%s)", devName, maj, min, drvVer, driver.Path())
	if maj != 12 || min != 1 {
		t.Fatalf("third-party sm_121a fixtures require sm_121 device, have sm_%d%d (%s)", maj, min, devName)
	}

	const n = 16384
	hostA := make([]float32, n+4)
	hostB := make([]float32, n+4)
	for i := range hostA {
		hostA[i] = float32(i + 1)
		hostB[i] = float32(2 * (i + 1))
	}
	a, err := cuda.Alloc[float32](dev, n+4)
	if err != nil {
		t.Fatal(err)
	}
	b, err := cuda.Alloc[float32](dev, n+4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := cuda.Alloc[float32](dev, n+4)
	if err != nil {
		t.Fatal(err)
	}
	scratch, err := cuda.Alloc[uint8](dev, 64)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.CopyFromHost(hostA); err != nil {
		t.Fatal(err)
	}
	if err := b.CopyFromHost(hostB); err != nil {
		t.Fatal(err)
	}

	loadFn := func(cubinHexPath, sym string) driver.Function {
		image, err := readCubinBytes(cubinHexPath)
		if err != nil {
			t.Fatal(err)
		}
		mod, err := cuda.LoadModule(dev, image)
		if err != nil {
			t.Fatalf("load %s: %v", cubinHexPath, err)
		}
		fn, err := mod.Function(sym)
		if err != nil {
			t.Fatalf("function %s: %v", sym, err)
		}
		return fn.Raw()
	}

	checkSum := func(label string, count, offset int) {
		t.Helper()
		got := make([]float32, n+4)
		if err := out.CopyToHost(got); err != nil {
			t.Fatalf("%s copy: %v", label, err)
		}
		for i := range count {
			want := hostA[offset+i] + hostB[offset+i]
			if got[i] != want {
				t.Fatalf("%s: out[%d] = %v, want %v", label, i, got[i], want)
			}
		}
	}

	// 1. Optional CuTeDSL vectorized cubin (aligned), if locally regenerated via gen.sh.
	const cuteVecPath = "../testdata/thirdparty/cutedsl_add_vec4.cubin.hex"
	if _, err := os.Stat(cuteVecPath); err == nil {
		rep, err := vetCubinFile(cuteVecPath, "", "", HostLaunchSpec{}, "")
		if err != nil {
			t.Fatal(err)
		}
		cuteVecFn := loadFn(cuteVecPath, rep.Kernels[0].Name)
		if err := dev.WithContext(func() error {
			return cuda.RawKernel(cuteVecFn).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(a.Slice(0, n), b.Slice(0, n), out.Slice(0, n))
		}); err != nil {
			t.Fatalf("cutedsl_add_vec4 aligned: %v", err)
		}
		checkSum("cutedsl_add_vec4 aligned", n, 0)
	}

	// 2. Triton scalar control with 4-byte slice offset (admitted).
	tritonScalarFn := loadFn("../testdata/thirdparty/triton_add_scalar.cubin.hex", "add_kernel")
	if err := dev.WithContext(func() error {
		return cuda.RawKernel(tritonScalarFn).Grid(n/128, 1, 1).Block(128, 1, 1).
			Launch(a.Slice(1, 1+n), b.Slice(0, n), out.Slice(0, n), int32(n), scratch, scratch)
	}); err != nil {
		t.Fatalf("triton_add_scalar 4B offset: %v", err)
	}
	checkSum("triton_add_scalar 4B offset", n, 1)

	// 3. Triton vectorized cubin (aligned).
	tritonVecFn := loadFn("../testdata/thirdparty/triton_add_vec4.cubin.hex", "add_kernel")
	if err := dev.WithContext(func() error {
		return cuda.RawKernel(tritonVecFn).Grid(n/512, 1, 1).Block(128, 1, 1).
			Launch(a.Slice(0, n), b.Slice(0, n), out.Slice(0, n), int32(n), scratch, scratch)
	}); err != nil {
		t.Fatalf("triton_add_vec4 aligned: %v", err)
	}
	checkSum("triton_add_vec4 aligned", n, 0)

	// 4. Triton vectorized cubin with 4-byte slice offset (must fault, run last).
	want := "MISALIGNED_ADDRESS"
	if os.Getenv("NV_SANITIZER_INJECTION_PORT_BASE") != "" {
		want = "LAUNCH_FAILED"
	}
	err = dev.WithContext(func() error {
		return cuda.RawKernel(tritonVecFn).Grid(n/512, 1, 1).Block(128, 1, 1).
			Launch(a.Slice(1, 1+n), b.Slice(0, n), out.Slice(0, n), int32(n), scratch, scratch)
	})
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("triton_add_vec4 4B offset: err = %v, want %s", err, want)
	}
}
