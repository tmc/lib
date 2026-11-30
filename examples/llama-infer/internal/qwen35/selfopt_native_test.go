//go:build linux && !tpu

package qwen35

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"
)

func TestSelfOptNativeGraph(t *testing.T) {
	if os.Getenv("QWEN35_LIVE_SELFOPT") == "" {
		t.Skip("set QWEN35_LIVE_SELFOPT=1 under gpu-lock")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("gpu-lock not held")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	candidates, err := selfOptCandidates()
	if err != nil {
		t.Fatal(err)
	}
	code, err := nvrtc.Compile(candidates[0].source, nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	mod, _, err := code.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mod.Close() })
	inc, err := mod.Function(selfOptKernel)
	if err != nil {
		t.Fatal(err)
	}
	const rows, cols = 128, 512
	w := &GPUWeight{Format: QuantFP8Block, Rows: rows, Cols: cols, ScaleCols: cols / 128}
	values := make([]byte, rows*cols)
	for i := range values {
		values[i] = 0x38 // E4M3 one
	}
	w.Data = selfOptTestBuffer(t, dev, stream, values)
	w.BlockScales = selfOptTestBuffer(t, dev, stream, []float32{1, 1, 1, 1})

	xHost := make([]float32, cols)
	x := selfOptTestBuffer(t, dev, stream, xHost)
	y := selfOptTestBuffer(t, dev, stream, make([]float32, rows))
	out := selfOptTestBuffer(t, dev, stream, make([]float32, rows))

	p := &selfOptProjection{
		weight: w,
		grid:   driver.Dim3{X: rows / 4, Y: 1, Z: 1},
		input:  selfOptTestBuffer(t, dev, stream, make([]float32, cols)),
	}
	p.stream, err = dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.stream.Close() })
	e := &Engine{dev: dev, stream: stream, selfOpt: p, graphs: make(map[int]*cudagraph.Exec)}
	e.k.gemvFP8BlockB1 = inc

	image, err := e.buildSelfOpt(ctx, candidates[1])
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = image.module.Close() })

	g, err := cudagraph.New(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = g.Close() })
	p.capture = g
	var bodyErr error
	if err := cudagraph.CaptureTo(stream, g, driver.StreamCaptureModeThreadLocal, func() {
		bodyErr = e.captureSelfOpt(x, y)
		if bodyErr == nil {
			bodyErr = out.CopyDeviceToDeviceAsync(y, stream)
		}
	}); err != nil {
		t.Fatal(err)
	}
	p.capture = nil
	if bodyErr != nil {
		t.Fatal(bodyErr)
	}
	graphExec, err := g.Instantiate()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = graphExec.Close() })
	e.graphs[1] = graphExec

	run := func(want float32) {
		t.Helper()
		if err := x.CopyFromHostAsync(xHost, stream); err != nil {
			t.Fatal(err)
		}
		if err := graphExec.Launch(stream); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, rows)
		if err := out.CopyToHostAsync(got, stream); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatal(err)
		}
		expected := make([]float32, rows)
		for i := range expected {
			expected[i] = want
		}
		if !slices.Equal(got, expected) {
			t.Fatalf("dependent output starts with %v, want %v", got[:4], expected[:4])
		}
	}

	run(0)
	if err := e.observeSelfOpt(); err != nil {
		t.Fatal(err)
	}
	if p.attempted || p.active != nil || p.stepsToCheck != 15 {
		t.Fatal("zero-input negative control did not leave the graph unchanged")
	}

	for i := range xHost {
		xHost[i] = 1
	}
	run(cols)
	// Force the known-admitted image for a deterministic restoration control.
	// An actual search has to meet the measured ABBA margin to do this.
	if err := graphExec.HotSwapNode(p.node, image.fn, p.grid); err != nil {
		t.Fatal(err)
	}
	run(cols)
	p.active, p.attempted, p.stepsToCheck = &image, true, 0
	clear(xHost)
	run(0)
	if err := e.observeSelfOpt(); err != nil {
		t.Fatal(err)
	}
	if p.active != nil || p.fatal != nil {
		t.Fatal("active graph was not restored after a degenerate canary")
	}
	for i := range xHost {
		xHost[i] = 1
	}
	run(cols)
}

func selfOptTestBuffer[T ~byte | ~float32](t *testing.T, dev *cuda.Device, stream *cuda.Stream, host []T) cuda.Slice[T] {
	t.Helper()
	b, err := cuda.Alloc[T](dev, len(host))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = b.Close() })
	if err := b.CopyFromHostAsync(host, stream); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatal(err)
	}
	return b
}
