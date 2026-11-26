//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func invariantAllocation[T any](t *testing.T, dev *cuda.Device, n int) cuda.Slice[T] {
	t.Helper()
	s, err := cuda.Alloc[T](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	return s
}

func invariantCheck(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func compareProjectionRow(t *testing.T, got, want []float32, width, row int) {
	t.Helper()
	for col, v := range got {
		if math.Float32bits(v) != math.Float32bits(want[col]) {
			t.Fatalf("width=%d row=%d projection[%d]: got %08x want %08x", width, row, col, math.Float32bits(v), math.Float32bits(want[col]))
		}
	}
}

// TestBatchInvariantProjectionBits runs only on an explicitly admitted GPU.
// It compares production single-row, decode-batched, and packed-prefill
// operators without loading external model weights.
func TestBatchInvariantProjectionBits(t *testing.T) {
	if os.Getenv("QWEN35_INVARIANT_NATIVE_TEST") != "1" {
		t.Skip("set QWEN35_INVARIANT_NATIVE_TEST=1 inside the GPU lease")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+InvariantKernelSourceCUDA+InvariantNVFP4KernelSourceCUDA, nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev), nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })

	const k, maxRows, maxBatch = 384, 145, 65
	cfg := new(Config)
	cfg.Quant.Method = "modelopt"
	e := &Engine{cfg: cfg, opts: EngineOptions{BatchInvariant: true}, dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())
	e.dXF16 = invariantAllocation[uint16](t, dev, 8*k)
	e.dInvariantX = invariantAllocation[uint16](t, dev, ((maxBatch+7)&^7)*k)
	e.dNormed = invariantAllocation[float32](t, dev, maxBatch*k)
	e.dLogits = invariantAllocation[float32](t, dev, maxBatch*maxRows)
	e.weights = &GPUModelWeights{}

	for _, spec := range []struct {
		name   string
		format QuantFormat
		rows   int
		head   bool
	}{
		{"block-fp8", QuantFP8Block, maxRows, false},
		{"tensor-fp8", QuantFP8Tensor, maxRows, false},
		{"nvfp4", QuantNVFP4, maxRows, false},
		{"bf16-trunk", QuantBF16, maxRows, false},
		{"bf16-small", QuantBF16, 48, false},
		{"bf16-head", QuantBF16, maxRows, true},
	} {
		t.Run(spec.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(47, 122))
			weight := GPUWeight{Format: spec.format, Rows: spec.rows, Cols: k, ScaleCols: k / 128, ScaleScalar: 0.00793}
			data := make([]byte, spec.rows*k)
			if spec.format == QuantNVFP4 {
				data = make([]byte, spec.rows*k/2)
				for i := range data {
					data[i] = byte(rng.IntN(256))
				}
			} else if spec.format == QuantBF16 {
				data = make([]byte, spec.rows*k*2)
				for i := 0; i < len(data); i += 2 {
					v := math.Float32bits(float32(rng.NormFloat64() * 0.2))
					binary.LittleEndian.PutUint16(data[i:], uint16(v>>16))
				}
			} else {
				for i := range data {
					// Cover signed values, subnormals and exponent transitions.
					// E4M3FN encodings 0x7f and 0xff are NaNs.
					data[i] = byte(rng.IntN(127)) | byte(rng.IntN(2)<<7)
				}
			}
			weight.Data = invariantAllocation[byte](t, dev, len(data))
			invariantCheck(t, weight.Data.CopyFromHost(data))
			if spec.format == QuantFP8Block {
				scales := []float32{0.00513, 0.00191, 0.0096, 0.00003, 0.00219, 0.000502}
				weight.BlockScales = invariantAllocation[float32](t, dev, len(scales))
				invariantCheck(t, weight.BlockScales.CopyFromHost(scales))
			}
			if spec.format == QuantNVFP4 {
				scales := make([]byte, spec.rows*k/16)
				for i := range scales {
					scales[i] = byte(rng.IntN(127))
				}
				weight.FP4Scales = invariantAllocation[byte](t, dev, len(scales))
				invariantCheck(t, weight.FP4Scales.CopyFromHost(scales))
			}
			e.weights.LMHead = weight

			input := make([]float32, maxBatch*k)
			for i := range input {
				input[i] = float32(rng.NormFloat64() * 0.5)
			}
			run := func(x []float32, n int, prefill bool) []float32 {
				t.Helper()
				invariantCheck(t, e.dNormed.Slice(0, n*k).CopyFromHost(x))
				switch {
				case prefill:
					invariantCheck(t, e.prefillInvariantLinear(&weight, e.dNormed, e.dLogits, n, false))
				case spec.head:
					invariantCheck(t, e.launchDecodeLMHead(n))
				default:
					invariantCheck(t, e.launchLinear(&weight, e.dNormed, e.dLogits, n, false))
				}
				invariantCheck(t, stream.Synchronize(context.Background()))
				result := make([]float32, n*spec.rows)
				invariantCheck(t, e.dLogits.Slice(0, len(result)).CopyToHost(result))
				for _, v := range result {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("nonfinite projection at width %d", n)
					}
				}
				return result
			}
			rows := func(x []float32, n int, prefill bool) {
				t.Helper()
				got := run(x, n, prefill)
				for row := range n {
					want := run(x[row*k:(row+1)*k], 1, false)
					compareProjectionRow(t, got[row*spec.rows:(row+1)*spec.rows], want, n, row)
				}
			}
			for n := 1; n <= 8; n++ {
				rows(input[:n*k], n, false)
				// Move the same first input to a different MMA column.
				rotated := append(append([]float32(nil), input[k:n*k]...), input[:k]...)
				rows(rotated, n, false)
			}
			if spec.name == "bf16-small" {
				layer := GPULayerWeights{InProjA: weight, InProjB: weight}
				e.dA = invariantAllocation[float32](t, dev, 8*spec.rows)
				e.dB = invariantAllocation[float32](t, dev, 8*spec.rows)
				for n := 1; n <= 8; n++ {
					want := run(input[:n*k], n, true)
					invariantCheck(t, e.convertXF32ToF16Pad8(e.dNormed, k, n))
					invariantCheck(t, e.launchDeltaProjections(&layer, n))
					invariantCheck(t, stream.Synchronize(context.Background()))
					for _, projection := range []cuda.Slice[float32]{e.dA, e.dB} {
						got := make([]float32, n*spec.rows)
						invariantCheck(t, projection.Slice(0, len(got)).CopyToHost(got))
						for row := range n {
							start := row * spec.rows
							compareProjectionRow(t, got[start:start+spec.rows], want[start:start+spec.rows], n, row)
						}
					}
				}
			}
			if !spec.head {
				for _, n := range []int{1, 7, 8, 9, 16, 17, 64, 65} {
					t.Run(fmt.Sprintf("prefill-%d", n), func(t *testing.T) { rows(input[:n*k], n, true) })
				}
			}
		})
	}
}
