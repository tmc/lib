//go:build linux && !tpu

package qwen35

import (
	"context"
	"fmt"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/tile/prefill"
)

func TestPackedFP8MMA(t *testing.T) {
	if os.Getenv("QWEN35_FP8_PREFILL_PROBE") != "1" {
		t.Skip("set QWEN35_FP8_PREFILL_PROBE=1 inside the GPU lease")
	}
	runPackedFP8MMA(t, false)
}

func TestTilePrefillBoundaryNative(t *testing.T) {
	if os.Getenv("QWEN35_TILE_PREFILL_PROBE") != "1" {
		t.Skip("set QWEN35_TILE_PREFILL_PROBE=1 under gpu-lock")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("gpu-lock required: %v", err)
	}
	runPackedFP8MMA(t, true)
}

func runPackedFP8MMA(t *testing.T, useTile bool) {
	t.Helper()
	invariantCheck(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+prefillFP8KernelSourceCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) > 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })

	const rows, cols, tokens = 145, 384, 277
	const groups = cols / 128
	e := &Engine{cfg: new(Config), opts: EngineOptions{PrefillFP8MMA: true}, dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())
	e.dPrefillXFP8 = invariantAllocation[uint8](t, dev, tokens*cols)
	e.dPrefillXFP8Scale = invariantAllocation[float32](t, dev, tokens*groups)
	dx := invariantAllocation[float32](t, dev, tokens*cols)
	dy := invariantAllocation[float32](t, dev, tokens*rows)

	values := []float32{0, .5, -.5, 1, -1, 2, -2, 4, -4}
	codes := []byte{0, 0x30, 0xb0, 0x38, 0xb8, 0x40, 0xc0, 0x48, 0xc8}
	scales := []float32{.25, .5, 1, 2, 4, 8}
	w := &GPUWeight{
		Format: QuantFP8Block, Rows: rows, Cols: cols, ScaleCols: groups,
		Data:        invariantAllocation[byte](t, dev, rows*cols),
		BlockScales: invariantAllocation[float32](t, dev, len(scales)),
	}
	weight := make([]byte, rows*cols)
	for r := range rows {
		for k := range cols {
			weight[r*cols+k] = codes[(2*r+3*k+k/17)%len(codes)]
		}
	}
	invariantCheck(t, w.Data.CopyFromHost(weight))
	invariantCheck(t, w.BlockScales.CopyFromHost(scales))

	input := make([]float32, tokens*cols)
	for token := range tokens {
		for k := range cols {
			scale := scales[(token+k/128)%len(scales)]
			value := values[(3*token+2*k+k/13)%len(values)]
			if k%128 == 0 {
				value = 448 // force the quantizer to recover the power-of-two scale
			}
			if token%17 == 0 && k/128 == 1 {
				value = 0 // all-zero activation group
			}
			input[token*cols+k] = value * scale
		}
	}
	invariantCheck(t, dx.CopyFromHost(input))
	counts := []int{1, 7, 8, 9, 16, 17, 64, 65, 127, 128, 129, tokens}
	if useTile {
		counts = []int{64, 65}
		p := prefill.BlockFP8{Tokens: maxPrefillChunk, Outputs: rows, Depth: cols}
		program, err := p.CompileDynamic(t.Context(), tileir.WithPath(os.Getenv("TILEIR_FP8_PREFILL_ASSEMBLER")))
		invariantCheck(t, err)
		kernel, err := program.Load(dev)
		invariantCheck(t, err)
		e.tilePrefill.kernels = map[tileProjection]*prefill.Kernel{{rows, cols}: kernel}
		t.Cleanup(e.tilePrefill.close)
		// Only quantization and Tile IR are available after this point.
		// A successful prefillLinear therefore witnesses the actual route.
		e.k.prefillFP8Block = nil
		e.k.prefillMMAFP8 = nil
	}
	for _, n := range counts {
		t.Run(fmt.Sprintf("tokens-%d", n), func(t *testing.T) {
			if useTile {
				invariantCheck(t, e.prefillLinear(w, dx, dy, n, true))
			} else {
				invariantCheck(t, e.prefillFP8MMA(w, dx, dy, n))
			}
			invariantCheck(t, stream.Synchronize(context.Background()))
			got := make([]float32, n*rows)
			invariantCheck(t, dy.Slice(0, len(got)).CopyToHost(got))
			for token := range n {
				for r := range rows {
					var want float32
					for k := range cols {
						v := values[(2*r+3*k+k/17)%len(values)]
						want += v * scales[(r/128)*groups+k/128] * input[token*cols+k]
					}
					if got[token*rows+r] != want {
						t.Fatalf("token %d output %d: got %g, want %g", token, r, got[token*rows+r], want)
					}
				}
			}
		})
	}
}
