//go:build linux && !tpu

package qwen35

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestSwiGLUInPlace(t *testing.T) {
	if os.Getenv("QWEN35_INVARIANT_NATIVE_TEST") != "1" {
		t.Skip("set QWEN35_INVARIANT_NATIVE_TEST=1 inside the GPU lease")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	e := &Engine{cfg: new(Config), dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())

	const n = 257
	gate := invariantAllocation[float32](t, dev, n+2)
	up := invariantAllocation[float32](t, dev, n+2)
	inputGate := make([]float32, n+2)
	inputUp := make([]float32, n+2)
	for i := range inputGate {
		inputGate[i] = float32(i%65-32) / 4
		inputUp[i] = float32(i%13-6) / 2
	}
	invariantCheck(t, gate.CopyFromHost(inputGate))
	invariantCheck(t, up.CopyFromHost(inputUp))
	invariantCheck(t, e.launchSwiGLU(gate, up, n))
	invariantCheck(t, stream.Synchronize(context.Background()))

	got := make([]float32, n+2)
	invariantCheck(t, gate.CopyToHost(got))
	for i := range n {
		g := float64(inputGate[i])
		want := g / (1 + math.Exp(-g)) * float64(inputUp[i])
		if delta := math.Abs(float64(got[i]) - want); !(delta <= 3e-6*(1+math.Abs(want))) {
			t.Fatalf("gate[%d] = %g, want %g", i, got[i], want)
		}
	}
	if !slices.Equal(got[n:], inputGate[n:]) {
		t.Fatal("inactive gate entries changed")
	}
	invariantCheck(t, up.CopyToHost(got))
	if !slices.Equal(got, inputUp) {
		t.Fatal("up input changed")
	}
}
