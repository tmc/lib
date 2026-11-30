//go:build linux && !tpu

package qwen35

import (
	"context"
	"math"
	"os"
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
	preamble, incumbent, err := selfOptIncumbentSource()
	if err != nil {
		t.Fatal(err)
	}
	code, err := nvrtc.Compile(preamble+incumbent, nvrtc.WithDeviceArch(dev))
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
	const rows, cols = 129, 2176
	w := &GPUWeight{Format: QuantFP8Block, Rows: rows, Cols: cols, ScaleCols: cols / 128}
	values := make([]byte, rows*cols)
	for i := range values {
		values[i] = 0x38 // E4M3 one
	}
	w.Data = selfOptTestBuffer(t, dev, stream, values)
	scales := make([]float32, ((rows+127)/128)*w.ScaleCols)
	for i := range scales {
		scales[i] = 1
	}
	w.BlockScales = selfOptTestBuffer(t, dev, stream, scales)

	xHost := make([]float32, cols)
	x := selfOptTestBuffer(t, dev, stream, xHost)
	y := selfOptTestBuffer(t, dev, stream, make([]float32, rows))
	out := selfOptTestBuffer(t, dev, stream, make([]float32, rows))

	p := &selfOptProjection{
		weight: w,
		grid:   driver.Dim3{X: (rows + 3) / 4, Y: 1, Z: 1},
		input:  selfOptTestBuffer(t, dev, stream, make([]float32, cols)),
	}
	p.stream, err = dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.stream.Close() })
	e := &Engine{dev: dev, stream: stream, selfOpt: p, graphs: make(map[int]*cudagraph.Exec)}
	e.k.gemvFP8BlockB1 = inc

	images := make([]selfOptImage, 0, len(candidates))
	for _, candidate := range candidates {
		image, err := e.buildSelfOpt(ctx, candidate)
		if err != nil {
			t.Fatalf("%s: %v", candidate.name, err)
		}
		t.Cleanup(func() { _ = image.module.Close() })
		images = append(images, image)
	}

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

	run := func() []float32 {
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
		return got
	}
	checkUniform := func(want float32) {
		t.Helper()
		for i, got := range run() {
			if got != want {
				t.Fatalf("row %d got %g, want %g", i, got, want)
			}
		}
	}
	checkParity := func(name string, want []float32) {
		t.Helper()
		for i, got := range run() {
			if math.Float32bits(got) != math.Float32bits(want[i]) {
				t.Fatalf("%s row %d got %g, want bitwise %g", name, i, got, want[i])
			}
		}
	}

	checkUniform(0)
	if err := e.observeSelfOpt(); err != nil {
		t.Fatal(err)
	}
	if p.attempted || p.active != nil || p.stepsToCheck != 15 {
		t.Fatal("zero-input negative control did not leave the graph unchanged")
	}
	for i := range xHost {
		xHost[i] = 1
	}
	checkUniform(cols)

	// Use signed, finite E4M3 values, different row-block scales and
	// non-integer FP32 inputs to expose order and indexing changes.
	fp8 := []byte{0x00, 0x2a, 0x38, 0x49, 0xb7, 0xd1, 0x01}
	for i := range values {
		values[i] = fp8[(i+i/cols)%len(fp8)]
	}
	for i := range xHost {
		xHost[i] = float32(i%53-26) / 37
	}
	for i := range scales {
		scales[i] = float32(i+1) / 13
	}
	if err := w.Data.CopyFromHostAsync(values, stream); err != nil {
		t.Fatal(err)
	}
	if err := w.BlockScales.CopyFromHostAsync(scales, stream); err != nil {
		t.Fatal(err)
	}
	want := run()

	// Force each vetted image for the deterministic parity and restoration
	// controls. The real search must also pass its measured ABBA gate.
	for i := range images {
		if err := graphExec.HotSwapNode(p.node, images[i].fn, images[i].grid); err != nil {
			t.Fatalf("%s: %v", images[i].name, err)
		}
		checkParity(images[i].name, want)
	}
	p.active, p.attempted, p.stepsToCheck = &images[len(images)-1], true, 0
	mixed := append([]float32(nil), xHost...)
	clear(xHost)
	checkUniform(0)
	if err := e.observeSelfOpt(); err != nil {
		t.Fatal(err)
	}
	if p.active != nil || p.fatal != nil {
		t.Fatal("active graph was not restored after a degenerate canary")
	}
	copy(xHost, mixed)
	checkParity("restored incumbent", want)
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
