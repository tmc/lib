package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// fp8DecodeKernels are the decode-path fp8 kernels of serve_step_f32.cu.
type fp8DecodeKernels struct {
	Quant     *cuda.Kernel `cuda:"ServeQuantRowsFP8"`
	Gemv      *cuda.Kernel `cuda:"ServeGemvFP8"`
	MatmulW16 *cuda.Kernel `cuda:"ServeMatmulW16"`
}

// fp8DecodeShapes are the decode linears of a dense 8B-class layer: the
// fused qkv, o, the fused gate and up, and down, as output columns by k.
var fp8DecodeShapes = []struct {
	name string
	n, k int
}{
	{"qkv", 6144, 4096},
	{"o", 4096, 4096},
	{"gate_up", 28672, 4096},
	{"down", 4096, 14336},
}

// TestNativeServeGemvFP8 runs the fp8 decode path, ServeQuantRowsFP8 then
// ServeGemvFP8, on the GPU at the shapes of a dense 8B-class layer, one
// row, and checks it against fp8RowsReference within fp8ErrorBound, as
// the host tests do. It then times it with CUDA events over many launches
// and logs the time per launch, the weight bandwidth it implies, and the
// time of 32 layers of the four linears, beside the bfloat16
// ServeMatmulW16 at the same shapes.
//
// Two fused layouts measured slower on the GB10 (2026-11-20, 32 layers:
// quant then GEMV 28.67 ms; quantizing into shared memory in the GEMV
// 37.31 ms; staging a float32 row and quantizing per product 63.93 ms;
// bfloat16 59.76 ms), so the step uses the two-kernel path.
func TestNativeServeGemvFP8(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	compiled, err := nvrtc.Compile(f32Source(), nvrtc.WithName("serve_step.cu"), nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	defer nvrtcxProgramCleaner{}.Close(compiled)
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	var kf fp8DecodeKernels
	if err := cuda.Bind(mod, &kf); err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	timer, err := cuda.NewEventTimer(dev, []*cuda.Stream{stream})
	if err != nil {
		t.Fatal(err)
	}
	defer timer.Close()

	const rows, iters = 1, 200
	warps := uint32(serveMatmulWarps)
	block := warps * 32
	var perLayer = map[string]time.Duration{}
	for _, sh := range fp8DecodeShapes {
		x, qx, sx, qw, sw, y0 := fp8Inputs(t, rows, sh.n, sh.k, 11)
		want := fp8RowsReference(qx, sx, qw, sw, y0, rows, sh.n, sh.k, false)
		bound := fp8ErrorBound(qx, sx, qw, sw, y0, rows, sh.n, sh.k, false)
		w16 := make([]uint16, sh.n*sh.k)
		for i := range w16 {
			w16[i] = bf16Bits(DecodeFP8E4M3(qw[i]) * sw[i/sh.k])
		}

		dx := mustUpload(t, dev, x)
		dw := mustUpload(t, dev, qw)
		dws := mustUpload(t, dev, sw)
		dw16 := mustUpload(t, dev, w16)
		dxq := mustAlloc[byte](t, dev, rows*sh.k)
		dxs := mustAlloc[float32](t, dev, rows)
		dy := mustAlloc[float32](t, dev, rows*sh.n)

		grid := (uint32(sh.n) + warps - 1) / warps
		launch := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(stream) }
		layouts := []struct {
			name string
			run  func() error
		}{
			{"quant+gemv", func() error {
				if err := launch(kf.Quant).Grid(rows, 1, 1).Block(256, 1, 1).Launch(dx, dxq, dxs, int32(sh.k)); err != nil {
					return err
				}
				return launch(kf.Gemv).Grid(grid, 1, 1).Block(block, 1, 1).
					Launch(dxq, dxs, dw, dws, dy, int32(rows), int32(sh.n), int32(sh.k), int32(0))
			}},
		}
		for _, l := range layouts {
			if err := l.run(); err != nil {
				t.Fatalf("%s %s: %v", sh.name, l.name, err)
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				t.Fatalf("%s %s: %v", sh.name, l.name, err)
			}
			got := make([]float32, rows*sh.n)
			if err := dy.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			g := make([]float64, len(got))
			for i, v := range got {
				g[i] = float64(v)
			}
			if d, bad := compareBound(want, g, bound); bad != 0 {
				t.Errorf("%s %s: %d of %d outputs outside the bound (max abs error %g)", sh.name, l.name, bad, len(want), d)
			}
			d := timeLaunches(t, timer, stream, iters, l.run)
			perLayer[l.name] += d
			t.Logf("%-8s %-10s %8.2f µs/launch  %6.1f GB/s of weights", sh.name, l.name,
				float64(d.Nanoseconds())/1e3, float64(sh.n*sh.k)/float64(d.Nanoseconds()))
		}
		d := timeLaunches(t, timer, stream, iters, func() error {
			return launch(kf.MatmulW16).Grid(grid, 1, 1).Block(block, 1, 1).
				Launch(dx, dw16, dy, int32(rows), int32(sh.n), int32(sh.k), int32(0))
		})
		perLayer["bf16 ServeMatmulW16"] += d
		t.Logf("%-8s %-10s %8.2f µs/launch  %6.1f GB/s of weights", sh.name, "bf16-w16",
			float64(d.Nanoseconds())/1e3, float64(2*sh.n*sh.k)/float64(d.Nanoseconds()))
		for _, s := range []interface{ Close() error }{dx, dw, dws, dw16, dxq, dxs, dy} {
			s.Close()
		}
	}
	for _, name := range []string{"quant+gemv", "bf16 ServeMatmulW16"} {
		t.Logf("32 layers of the four linears, %s: %.2f ms", name, 32*float64(perLayer[name].Nanoseconds())/1e6)
	}
}

// timeLaunches returns the mean time of one run over iters runs, after a
// warmup of iters/10.
func timeLaunches(t *testing.T, timer *cuda.EventTimer, stream *cuda.Stream, iters int, run func() error) time.Duration {
	t.Helper()
	for range iters / 10 {
		if err := run(); err != nil {
			t.Fatal(err)
		}
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatal(err)
	}
	d, err := timer.Measure(func() error {
		for range iters {
			if err := run(); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if d <= 0 {
		t.Fatalf("timer did not resolve %d launches", iters)
	}
	return d / time.Duration(iters)
}

func mustAlloc[T any](t *testing.T, dev *cuda.Device, n int) cuda.Slice[T] {
	t.Helper()
	s, err := cuda.Alloc[T](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func mustUpload[T any](t *testing.T, dev *cuda.Device, v []T) cuda.Slice[T] {
	t.Helper()
	s := mustAlloc[T](t, dev, len(v))
	if err := s.CopyFromHost(v); err != nil {
		t.Fatal(err)
	}
	return s
}
