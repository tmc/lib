//go:build linux && !tpu

package qwen35

import (
	"context"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func TestNativeNextRoutedFP8(t *testing.T) {
	if os.Getenv("QWEN35_NEXT_NATIVE") != "1" {
		t.Skip("set QWEN35_NEXT_NATIVE=1 under gpu-lock")
	}
	_, err := lock.Inherited(os.Getenv)
	invariantCheck(t, err)
	invariantCheck(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+MoEKernelSourceCUDA+NextMoEKernelSourceCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) > 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	e := &Engine{cfg: &Config{ModelType: "qwen3_next"}, dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())

	const experts, top, rows, cols = 512, 10, 128, 256
	logits := make([]float32, experts)
	for i := range logits {
		logits[i] = float32(i) / 512
	}
	dLogits := invariantAllocation[float32](t, dev, len(logits))
	dExperts := invariantAllocation[int32](t, dev, top)
	dProb := invariantAllocation[float32](t, dev, top)
	invariantCheck(t, dLogits.CopyFromHost(logits))
	invariantCheck(t, e.k.nextRoute.Grid(1, 1, 1).Block(experts, 1, 1).On(stream).Launch(
		dLogits.Ptr(), dExperts.Ptr(), dProb.Ptr(), int32(experts), int32(top)))

	weights := make([]byte, experts*rows*cols)
	scales := make([]uint16, experts*cols/128)
	input := make([]float32, cols)
	for i := range input {
		input[i] = float32(i%7 - 3)
	}
	for i := range weights {
		weights[i] = []byte{0x38, 0xb8, 0x40, 0xc0}[(i+i/17+i/(rows*cols))%4]
	}
	for i := range scales {
		scales[i] = []uint16{0x3f80, 0x3f00, 0x4000}[i%3]
	}
	w := invariantAllocation[byte](t, dev, len(weights))
	s := invariantAllocation[uint16](t, dev, len(scales))
	x := invariantAllocation[float32](t, dev, len(input))
	y := invariantAllocation[float32](t, dev, top*rows)
	invariantCheck(t, w.CopyFromHost(weights))
	invariantCheck(t, s.CopyFromHost(scales))
	invariantCheck(t, x.CopyFromHost(input))
	invariantCheck(t, e.k.nextMoEFP8.Grid(rows/4, top, 1).Block(128, 1, 1).On(stream).Launch(
		w.Ptr(), s.Ptr(), dExperts.Ptr(), x.Ptr(), y.Ptr(), int32(rows), int32(cols), int32(top), int32(0)))
	invariantCheck(t, stream.Synchronize(context.Background()))

	routes, prob, got := make([]int32, top), make([]float32, top), make([]float32, top*rows)
	invariantCheck(t, dExperts.CopyToHost(routes))
	invariantCheck(t, dProb.CopyToHost(prob))
	invariantCheck(t, y.CopyToHost(got))
	var denom float64
	for i := range top {
		denom += math.Exp(-float64(i) / 512)
	}
	for i, route := range routes {
		expert := experts - 1 - i
		if int(route) != expert {
			t.Fatalf("route %d: got expert %d, want %d", i, route, expert)
		}
		if want := math.Exp(-float64(i)/512) / denom; !(math.Abs(float64(prob[i])-want) < 1e-7) {
			t.Fatalf("probability %d: got %g, want %g", i, prob[i], want)
		}
		for row := range rows {
			var want float32
			for k, activation := range input {
				w := weights[(expert*rows+row)*cols+k]
				value := map[byte]float32{0x38: 1, 0xb8: -1, 0x40: 2, 0xc0: -2}[w]
				scale := math.Float32frombits(uint32(scales[expert*(cols/128)+k/128]) << 16)
				want += value * activation * scale
			}
			if got[i*rows+row] != want {
				t.Fatalf("route %d row %d: got %g, want %g", i, row, got[i*rows+row], want)
			}
		}
	}
	t.Logf("exact routed FP32 words=%d; normalized route weights matched scalar reference", len(got))
}
