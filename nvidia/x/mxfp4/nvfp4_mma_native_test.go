// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestNVFP4GEMVNative launches EmitNVFP4GEMV's kernel on an sm_120-family
// GPU (GB10 is sm_121a) and compares y with NVFP4Weight.GEMV, as
// TestNVFP4GEMVHostEmu does on the host. It is the only check of the
// instruction's real fragment and scale-selector layout: the emulator and
// the Go model encode the same reading of the PTX ISA as the emitter.
//
// As a positive control it reruns with every normal weight scale halved
// (E4M3 code-8) and requires the comparison to fail.
//
// It skips without a CUDA driver or an sm_120-family device.
func TestNVFP4GEMVNative(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(ctx, t, cudatest.MinCompute(12, 0))
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 {
		t.Skipf("SKIPPED, NOT VERIFIED: sm_%d%d is not in the sm_120 family", major, minor)
	}
	arch := fmt.Sprintf("sm_%d%da", major, minor)

	const n, k = 48, 192
	src, err := EmitNVFP4GEMV("nvfp4_gemv", NVFP4GEMVConfig{N: n, K: k, TargetArch: arch})
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithName("nvfp4_gemv.cu"), nvrtcx.WithPhysicalArchTarget(arch), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatalf("compile for %s: %v", arch, err)
	}
	module, _, err := compiled.LoadOwnedOutput(dev, nvrtcx.OutputCUBIN)
	if module != nil {
		owner.Defer(module.Close)
	}
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	kernel, err := module.Function("nvfp4_gemv")
	if err != nil {
		t.Fatal(err)
	}

	for _, batch := range []int{1, 3, 8} {
		f := newNVFP4GEMVFixture(t, n, k, batch)
		y := runNVFP4GEMVNative(t, dev, owner, kernel, f.w.Packed, f.w.Scales, f.xPacked, f.xScales, f.w.TensorScale, f.n, f.batch)
		f.check(t, y)

		halved := make([]byte, len(f.w.Scales))
		for i, c := range f.w.Scales {
			halved[i] = c
			if c >= 16 { // normal E4M3: one exponent step down
				halved[i] = c - 8
			}
		}
		y = runNVFP4GEMVNative(t, dev, owner, kernel, f.w.Packed, halved, f.xPacked, f.xScales, f.w.TensorScale, f.n, f.batch)
		var worst float64
		for i, want := range f.want {
			if want != 0 {
				worst = max(worst, math.Abs(float64(y[i]-want)/float64(want)))
			}
		}
		if worst < 0.25 {
			t.Fatalf("batch %d: halved weight scales moved y by at most %.3g of the oracle; the comparison cannot see a scale fault", batch, worst)
		}
	}
}

// runNVFP4GEMVNative uploads an NVFP4 weight with n rows and a batch of NVFP4
// activations, launches kernel with grid n/16, and returns y, [batch, n].
// y starts as NaN, so an element the kernel does not store cannot match.
func runNVFP4GEMVNative(t *testing.T, dev *cuda.Device, owner *cudatest.DeviceOwner, kernel *cuda.Kernel,
	wPacked, wScales, xPacked, xScales []byte, alpha float32, n, batch int) []float32 {
	t.Helper()
	upload := func(data []byte) cudamem.Slice[uint8] {
		s, err := cudamem.Alloc[uint8](dev, len(data))
		if err != nil {
			t.Fatal(err)
		}
		owner.Defer(s.Free)
		if err := s.CopyFromHost(data); err != nil {
			t.Fatal(err)
		}
		return s
	}
	wP, wS := upload(wPacked), upload(wScales)
	xP, xS := upload(xPacked), upload(xScales)
	y, err := cudamem.Alloc[float32](dev, batch*n)
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(y.Free)
	out := make([]float32, batch*n)
	for i := range out {
		out[i] = float32(math.NaN())
	}
	if err := y.CopyFromHost(out); err != nil {
		t.Fatal(err)
	}
	err = dev.WithContext(func() error {
		if err := cudalaunch.OwnedKernel(kernel).Grid(uint32(n/16), 1, 1).Block(32, 1, 1).
			Launch(wP, wS, xP, xS, alpha, y, int32(batch)); err != nil {
			return fmt.Errorf("launch: %w", err)
		}
		return y.CopyToHost(out)
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}
