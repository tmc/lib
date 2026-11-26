//go:build linux && !tpu

package qwen35

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7DualFP8Projection(t *testing.T) {
	if os.Getenv("QWEN35_M7_DUAL_FP8_PROBE") != "1" {
		t.Skip("set QWEN35_M7_DUAL_FP8_PROBE=1 inside the GPU lease")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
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
	pair, err := mod.Function("qwen35_m7_dual_fp8_probe")
	invariantCheck(t, err)

	t.Run("delta-state-banks", func(t *testing.T) { testM7DeltaBanks(t, e, pair) })
	t.Run("attention-kv-banks", func(t *testing.T) { testM7AttentionBanks(t, e, pair) })

	for _, shape := range []struct{ rows, cols int }{{1, 128}, {145, 256}, {143, 384}, {17408, 5120}} {
		t.Run(fmt.Sprintf("%dx%d", shape.rows, shape.cols), func(t *testing.T) {
			const batch = 7
			rows, cols := shape.rows, shape.cols
			rng := rand.New(rand.NewPCG(71, 83))
			weights := make([]byte, rows*cols)
			for i := range weights {
				weights[i] = byte(rng.Uint32())
				if weights[i]&0x7f == 0x7f {
					weights[i]--
				}
			}
			scales := make([]float32, ((rows+127)/128)*(cols/128))
			for i := range scales {
				scales[i] = 0.001 + 0.03*rng.Float32()
			}
			w := GPUWeight{Format: QuantFP8Block, Rows: rows, Cols: cols, ScaleCols: cols / 128,
				Data:        invariantAllocation[byte](t, dev, len(weights)),
				BlockScales: invariantAllocation[float32](t, dev, len(scales))}
			invariantCheck(t, w.Data.CopyFromHost(weights))
			invariantCheck(t, w.BlockScales.CopyFromHost(scales))

			input := make([]float32, batch*cols)
			x := invariantAllocation[float32](t, dev, len(input))
			var xf [2]cuda.Slice[uint16]
			var ordinary, paired [2]cuda.Slice[float32]
			// Distinct inputs and outputs for each B8 accumulation chain.
			for i := range xf {
				for j := range input {
					input[j] = float32(rng.NormFloat64())
				}
				invariantCheck(t, x.CopyFromHost(input))
				xf[i] = invariantAllocation[uint16](t, dev, 8*cols)
				e.dXF16 = xf[i]
				invariantCheck(t, e.convertXF32ToF16Pad8(x, cols, batch))
				invariantCheck(t, stream.Synchronize(context.Background()))
				ordinary[i] = invariantAllocation[float32](t, dev, batch*rows)
				paired[i] = invariantAllocation[float32](t, dev, batch*rows)
			}
			launchOrdinary := func(i int) {
				e.dXF16 = xf[i]
				invariantCheck(t, e.launchLinearMMA(&w, ordinary[i], batch))
			}
			launchPaired := func() {
				invariantCheck(t, pair.Grid(uint32((rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
					w.Data.Ptr(), w.BlockScales.Ptr(), xf[0].Ptr(), xf[1].Ptr(), paired[0].Ptr(), paired[1].Ptr(),
					int32(rows), int32(cols), int32(w.ScaleCols)))
			}
			launchOrdinary(0)
			launchOrdinary(1)
			launchPaired()
			invariantCheck(t, stream.Synchronize(context.Background()))
			for i := range paired {
				got, want := make([]float32, batch*rows), make([]float32, batch*rows)
				invariantCheck(t, paired[i].CopyToHost(got))
				invariantCheck(t, ordinary[i].CopyToHost(want))
				for slot := range batch {
					a, b := slot*rows, (slot+1)*rows
					compareProjectionRow(t, got[a:b], want[a:b], i+1, slot)
				}
			}
			if rows != 17408 {
				return
			}

			// Both arms use pre-padded F16 activations. The 89 MB weight
			// payload exceeds cache capacity on the intended native verifier.
			const iterations = 64
			start, err := dev.NewEvent()
			invariantCheck(t, err)
			t.Cleanup(func() { invariantCheck(t, start.Close()) })
			end, err := dev.NewEvent()
			invariantCheck(t, err)
			t.Cleanup(func() { invariantCheck(t, end.Close()) })
			launch := [...]func(){
				func() { launchOrdinary(0) },
				func() { launchOrdinary(0); launchOrdinary(1) },
				launchPaired,
			}
			var timings [3][]time.Duration
			for _, arm := range []int{0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0} {
				for range 8 {
					launch[arm]()
				}
				invariantCheck(t, start.Record(stream))
				for range iterations {
					launch[arm]()
				}
				invariantCheck(t, end.Record(stream))
				invariantCheck(t, end.Synchronize(context.Background()))
				elapsed, err := end.ElapsedSince(start)
				invariantCheck(t, err)
				elapsed /= iterations
				timings[arm] = append(timings[arm], elapsed)
				t.Logf("arm=%d duration=%s", arm, elapsed)
			}
			var medians [3]time.Duration
			for i, arm := range timings {
				slices.Sort(arm)
				medians[i] = (arm[1] + arm[2]) / 2
			}
			t.Logf("median old-single=%s two-old=%s paired=%s paired/single=%.4f",
				medians[0], medians[1], medians[2], float64(medians[2])/float64(medians[0]))
			if medians[2] >= medians[1] {
				t.Errorf("paired witness did not beat two ordinary B8 projections")
			}
		})
	}
}
