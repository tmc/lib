//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7DualBF16Head(t *testing.T) {
	if os.Getenv("QWEN35_M7_DUAL_BF16_HEAD_PROBE") != "1" {
		t.Skip("set QWEN35_M7_DUAL_BF16_HEAD_PROBE=1 inside the GPU lease")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualBF16HeadProbeCUDA,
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
	pair, err := mod.Function("qwen35_m7_dual_bf16_head_probe")
	invariantCheck(t, err)

	for _, shape := range []struct{ rows, cols int }{{1, 64}, {145, 128}, {143, 192}, {8192, 5120}} {
		t.Run(fmt.Sprintf("%dx%d", shape.rows, shape.cols), func(t *testing.T) {
			const batch = 7
			rows, cols := shape.rows, shape.cols
			rng := rand.New(rand.NewPCG(71, 83))
			weights := make([]byte, 2*rows*cols)
			for i := 0; i < len(weights); i += 2 {
				v := (rng.Float32() - .5) * 2
				binary.LittleEndian.PutUint16(weights[i:], F32ToBF16(v))
			}
			w := GPUWeight{Format: QuantBF16, Rows: rows, Cols: cols,
				Data: invariantAllocation[byte](t, dev, len(weights))}
			invariantCheck(t, w.Data.CopyFromHost(weights))
			e.weights = &GPUModelWeights{LMHead: w}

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
				xf[i] = invariantAllocation[uint16](t, dev, batch*cols)
				ordinary[i] = invariantAllocation[float32](t, dev, batch*rows)
				paired[i] = invariantAllocation[float32](t, dev, batch*rows)
				e.dXF16, e.dNormed, e.dLogits = xf[i], x, ordinary[i]
				invariantCheck(t, e.launchDecodeLMHead(batch))
				invariantCheck(t, stream.Synchronize(context.Background()))
			}
			launchOrdinary := func(i int) {
				invariantCheck(t, e.k.gemvBF16B8.Grid(uint32((rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
					w.Data.Ptr(), xf[i].Ptr(), ordinary[i].Ptr(), int32(rows), int32(cols), int32(batch)))
			}
			launchPaired := func() {
				invariantCheck(t, pair.Grid(uint32((rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
					w.Data.Ptr(), xf[0].Ptr(), xf[1].Ptr(), paired[0].Ptr(), paired[1].Ptr(),
					int32(rows), int32(cols)))
			}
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
			if rows != 8192 {
				return
			}

			// Both arms use the same converted BF16 activations. The
			// timing slice has the real head reduction width and 84 MB of weights.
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
