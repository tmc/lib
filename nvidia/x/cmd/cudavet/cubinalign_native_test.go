//go:build native

package main

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// TestCubinAlignNative runs the launches of testdata/src/cubinalign on a GPU.
// The launches cubinalign passes must run and compute the right values; the
// one it reports must fault with a misaligned address. The faulting launch
// is last, because the fault leaves the context unusable.
//
// Run it under the host's GPU lock, and under compute-sanitizer to see the
// faulting PC:
//
//	gpu-lock compute-sanitizer go test -tags native -run CubinAlignNative ./cudavet
func TestCubinAlignNative(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	image, err := readCubin("../../isa/sass/testdata/align/align.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cuda.LoadModule(dev, image)
	if err != nil {
		t.Fatal(err)
	}
	fn := func(name string) driver.Function {
		k, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		return k.Raw()
	}

	const n = 1 << 12
	host := make([]float32, n)
	for i := range host {
		host[i] = float32(i + 1)
	}
	in, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	out, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	if err := in.CopyFromHost(host); err != nil {
		t.Fatal(err)
	}

	// run launches kernel over src with threads threads and returns the
	// first m output values, or the error the launch or copy reports.
	run := func(kernel string, src cuda.Slice[float32], count int32, threads, m int) ([]float32, error) {
		err := dev.WithContext(func() error {
			return cuda.RawKernel(fn(kernel)).Grid(uint32(threads+255)/256, 1, 1).Block(256, 1, 1).
				Launch(src, out, float32(2), count)
		})
		if err != nil {
			return nil, err
		}
		got := make([]float32, n)
		if err := out.CopyToHost(got); err != nil {
			return nil, err
		}
		return got[:m], nil
	}
	check := func(name string, got []float32, err error, first int) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for i, v := range got {
			if want := 2 * float32(first+i); v != want {
				t.Fatalf("%s: out[%d] = %v, want %v", name, i, v, want)
			}
		}
		t.Logf("%s: %d values correct", name, len(got))
	}

	got, err := run("scale4", in, n/4, n/4, n)
	check("scale4, aligned", got, err, 1)
	got, err = run("scale1", in.Slice(1, n), n-1, n-1, n-1)
	check("scale1, one float in", got, err, 2)
	got, err = run("scale4guarded", in.Slice(1, n), n-1, (n-1+3)/4, n-1)
	check("scale4guarded, one float in", got, err, 2)

	// compute-sanitizer reports the misaligned access itself, with its PC,
	// and the driver then returns an unspecified launch failure.
	want := "MISALIGNED_ADDRESS"
	if os.Getenv("NV_SANITIZER_INJECTION_PORT_BASE") != "" {
		want = "LAUNCH_FAILED"
	}
	_, err = run("scale4", in.Slice(1, n), (n-1)/4, (n-1)/4, 0)
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("scale4, one float in: err = %v, want %s", err, want)
	}
	t.Logf("scale4, one float in: %v", err)
}
