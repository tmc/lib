package egraph_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

// TestScaledFP8GEMVMatchesReference is the value oracle for the hand-written
// FP8 template. It was compile-gated only, and a dequantise-and-GEMV kernel
// that returns finite numbers for any input is exactly the shape that survives
// a compile gate while computing something else.
//
// The block widths include one that is not a whole number of warps, because
// the kernel reduces per-warp partials into shared memory and that is where
// the equivalent code in fused_rmsnorm_gemv was wrong.
func TestScaledFP8GEMVMatchesReference(t *testing.T) {
	for _, threads := range []uint32{1, 17, 31, 32, 33, 48, 64, 96, 128} {
		t.Run(fmt.Sprintf("block%d", threads), func(t *testing.T) {
			testFP8GEMV(t, threads)
		})
	}
}

func testFP8GEMV(t *testing.T, threads uint32) {
	dev, owners := requireNativeDevice(t)
	compiled, err := nvrtc.Compile(egraph.ScaledFP8GEMVTemplate,
		nvrtc.WithName("fp8.cu"),
		nvrtc.WithDeviceArch(dev),
		nvrtc.WithNoCache(),
	)
	owners.addError(err)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	mod, err := compiled.Load(dev)
	owners.addError(err)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	owners.add(func() error { return dev.WithContext(mod.Close) })
	fn, err := mod.Function("ScaledFP8GEMV")
	if err != nil {
		t.Fatal(err)
	}

	const (
		inDim  = 128
		outDim = 8
	)
	x := make([]float32, inDim)
	for i := range x {
		x[i] = float32((i*13)%17-8) / 8
	}
	// Sweep byte values so the test covers normals, subnormals and both signs
	// rather than one narrow band of the encoding.
	w := make([]byte, outDim*inDim)
	for i := range w {
		w[i] = byte(i * 7)
		if w[i]&0x7f == 0x7f {
			w[i]-- // Keep the reduction tests finite.
		}
	}
	// Exercise both reserved NaN encodings in dedicated rows.
	w[0], w[inDim] = 0x7f, 0xff
	scale := make([]float32, outDim)
	for i := range scale {
		scale[i] = float32(i+1) / 4
	}

	dx := deviceSlice(t, owners, dev, x)
	dw := deviceSlice(t, owners, dev, w)
	ds := deviceSlice(t, owners, dev, scale)
	dout := deviceSlice(t, owners, dev, make([]float32, outDim))
	stream, err := dev.NewStream()
	if stream != nil {
		owners.add(stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	if err := cuda.RawKernel(fn).Grid(outDim, 1, 1).Block(threads, 1, 1).On(stream).Launch(
		dx, dw, ds, dout, int32(inDim), int32(outDim),
	); err != nil {
		t.Fatalf("launch: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("synchronize: %v", err)
	}
	got := make([]float32, outDim)
	if err := dev.WithContext(func() error { return dout.CopyToHost(got) }); err != nil {
		t.Fatal(err)
	}

	want := ref.ScaledFP8GEMVFloat64(x, w, scale, inDim, outDim)
	for i := range want {
		if math.IsNaN(float64(want[i])) {
			if !math.IsNaN(float64(got[i])) {
				t.Errorf("out[%d] = %v, want NaN", i, got[i])
			}
			continue
		}
		tol := 1e-4 * math.Max(1, math.Abs(float64(want[i])))
		if diff := math.Abs(float64(got[i] - want[i])); math.IsNaN(diff) || diff > tol {
			t.Errorf("out[%d] = %v, want %v (diff %v)", i, got[i], want[i], diff)
		}
	}
}
