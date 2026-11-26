//go:build linux && !tpu

package qwen35

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestNativeMTPNVPairProjectionBits(t *testing.T) {
	requireNativeMTPPair(t)
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+mtpPairKernelSourceCUDA+mtpNVPairKernelSourceCUDA,
		nvrtc.WithName("qwen35_mtp_nvpair.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })

	for _, format := range []QuantFormat{QuantNVFP4, QuantFP8Tensor} {
		name := format.String()
		one, err := mod.Function("qwen35_gemv_" + name + "_b1")
		invariantCheck(t, err)
		pair, err := mod.Function("qwen35_mtp_pair_" + name)
		invariantCheck(t, err)
		for _, dims := range [][2]int{
			{1, 1}, {1, 7}, {1, 17}, {1, 33}, {1, 47}, {3, 32}, {5, 96},
			{129, 128}, {145, 1056}, {1025, 5120},
		} {
			rows, cols := dims[0], dims[1]
			t.Run(fmt.Sprintf("%s/%dx%d", name, rows, cols), func(t *testing.T) {
				testMTPNVPairProjection(t, dev, stream, one, pair, format, rows, cols)
			})
		}
	}
}

func testMTPNVPairProjection(t *testing.T, dev *cuda.Device, stream *cuda.Stream,
	one, pair *cuda.Kernel, format QuantFormat, rows, cols int,
) {
	t.Helper()
	rng := rand.New(rand.NewPCG(uint64(rows), uint64(cols)))
	w := CPUWeight{Format: format, Rows: rows, Cols: cols, ScaleScalar: 0.00793}
	var dsc cuda.Slice[byte]
	if format == QuantNVFP4 {
		// Use padding only for the single-row odd-K probes. The B1
		// kernel's floor-stride layout is then never used on row one.
		w.Data = make([]byte, rows*ceilDiv(cols, 2))
		w.FP4Scales = make([]byte, rows*ceilDiv(cols, 16))
		for i := range w.Data {
			w.Data[i] = byte(rng.IntN(256))
		}
		for i := range w.FP4Scales {
			w.FP4Scales[i] = byte(rng.IntN(83) + 1)
		}
		dsc = invariantAllocation[byte](t, dev, len(w.FP4Scales))
		invariantCheck(t, dsc.CopyFromHost(w.FP4Scales))
	} else {
		w.Data = make([]byte, rows*cols)
		for i := range w.Data {
			w.Data[i] = byte(rng.IntN(127)) | byte(rng.IntN(2)<<7)
		}
	}
	if rows > 1 && !mtpNVPairLayout(format, rows, cols, len(w.Data), len(w.FP4Scales)) {
		t.Fatal("misaligned multi-row test fixture")
	}
	dw := invariantAllocation[byte](t, dev, len(w.Data))
	invariantCheck(t, dw.CopyFromHost(w.Data))
	var inputs, baseline, paired [2]cuda.Slice[float32]
	var hostX [2][]float32
	grid := uint32(ceilDiv(rows, 4))
	arg := []any{dw.Ptr()}
	if format == QuantNVFP4 {
		arg = append(arg, dsc.Ptr())
	}
	arg = append(arg, w.ScaleScalar)
	for i := range inputs {
		hostX[i] = make([]float32, cols)
		for j := range hostX[i] {
			hostX[i][j] = float32(rng.IntN(4097)-2048) / 2048
		}
		inputs[i] = invariantAllocation[float32](t, dev, cols)
		baseline[i] = invariantAllocation[float32](t, dev, rows)
		paired[i] = invariantAllocation[float32](t, dev, rows)
		invariantCheck(t, inputs[i].CopyFromHost(hostX[i]))
		invariantCheck(t, one.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
			append(arg, inputs[i].Ptr(), baseline[i].Ptr(), int32(rows), int32(cols))...,
		))
	}
	invariantCheck(t, pair.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
		append(arg, inputs[0].Ptr(), inputs[1].Ptr(), paired[0].Ptr(), paired[1].Ptr(), int32(rows), int32(cols))...,
	))
	invariantCheck(t, stream.Synchronize(context.Background()))
	for token := range inputs {
		got, want := make([]float32, rows), make([]float32, rows)
		invariantCheck(t, paired[token].CopyToHost(got))
		invariantCheck(t, baseline[token].CopyToHost(want))
		compareProjectionRow(t, got, want, 2, token)
		for row, value := range want {
			expect := mtpModelOptB1Row(w, row, hostX[token])
			if math.Float32bits(value) != math.Float32bits(expect) {
				t.Fatalf("token %d row %d: B1 bits %08x, CPU bits %08x",
					token, row, math.Float32bits(value), math.Float32bits(expect))
			}
		}
	}
}
