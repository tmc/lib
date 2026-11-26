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

func TestNativeMTPPairProjectionBits(t *testing.T) {
	if os.Getenv("QWEN35_MTP_PAIR_NATIVE") != "1" {
		t.Skip("set QWEN35_MTP_PAIR_NATIVE=1 inside the GPU lease")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("native MTP projection needs gpu-lock")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+mtpPairKernelSourceCUDA,
		nvrtc.WithName("qwen35_mtp_pair.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })

	for _, spec := range []struct {
		format QuantFormat
		suffix string
	}{
		{QuantFP8Block, "fp8_block"},
		{QuantBF16, "bf16"},
	} {
		one, err := mod.Function("qwen35_gemv_" + spec.suffix + "_b1")
		invariantCheck(t, err)
		pair, err := mod.Function("qwen35_mtp_pair_" + spec.suffix)
		invariantCheck(t, err)
		for _, dims := range [][2]int{
			{1, 7}, {1, 17}, {1, 271}, {3, 32}, {4, 128}, {5, 144},
			{129, 272}, {145, 528}, {1025, 5120},
		} {
			rows, cols := dims[0], dims[1]
			t.Run(fmt.Sprintf("%s/%dx%d", spec.suffix, rows, cols), func(t *testing.T) {
				c := newMTPPairProjection(t, dev, spec.format, rows, cols)
				for token := range c.input {
					launch := one.Grid(uint32(ceilDiv(rows, 4)), 1, 1).Block(128, 1, 1).On(stream)
					if spec.format == QuantFP8Block {
						err = launch.Launch(c.weight.Ptr(), c.scale.Ptr(), c.input[token].Ptr(), c.base[token].Ptr(),
							int32(rows), int32(cols), int32(ceilDiv(cols, 128)))
					} else {
						err = launch.Launch(c.weight.Ptr(), c.input[token].Ptr(), c.base[token].Ptr(), int32(rows), int32(cols))
					}
					invariantCheck(t, err)
				}
				launch := pair.Grid(uint32(ceilDiv(rows, 4)), 1, 1).Block(128, 1, 1).On(stream)
				if spec.format == QuantFP8Block {
					err = launch.Launch(c.weight.Ptr(), c.scale.Ptr(), c.input[0].Ptr(), c.input[1].Ptr(),
						c.pair[0].Ptr(), c.pair[1].Ptr(), int32(rows), int32(cols), int32(ceilDiv(cols, 128)))
				} else {
					err = launch.Launch(c.weight.Ptr(), c.input[0].Ptr(), c.input[1].Ptr(),
						c.pair[0].Ptr(), c.pair[1].Ptr(), int32(rows), int32(cols))
				}
				invariantCheck(t, err)
				invariantCheck(t, stream.Synchronize(context.Background()))
				for pos := range c.pair {
					got, want := make([]float32, rows), make([]float32, rows)
					invariantCheck(t, c.base[pos].CopyToHost(want))
					invariantCheck(t, c.pair[pos].CopyToHost(got))
					compareProjectionRow(t, got, want, 2, pos)
					for row, value := range want {
						oracle := mtpB1Row(c.cpu, row, c.values[pos])
						if math.Float32bits(value) != math.Float32bits(oracle) {
							t.Fatalf("token %d row %d: B1 bits %08x, CPU reference %08x",
								pos, row, math.Float32bits(value), math.Float32bits(oracle))
						}
					}
				}
			})
		}
	}
}

type mtpPairProjection struct {
	weight            cuda.Slice[byte]
	scale             cuda.Slice[float32]
	input, base, pair [2]cuda.Slice[float32]
	values            [2][]float32
	cpu               CPUWeight
}

func newMTPPairProjection(t *testing.T, dev *cuda.Device, format QuantFormat, rows, cols int) mtpPairProjection {
	t.Helper()
	rng := rand.New(rand.NewPCG(uint64(rows), uint64(cols)))
	p := mtpPairProjection{cpu: CPUWeight{Format: format, Rows: rows, Cols: cols}}
	switch format {
	case QuantFP8Block:
		p.cpu.Data = make([]byte, rows*cols)
		for i := range p.cpu.Data {
			p.cpu.Data[i] = byte(rng.IntN(127)) | byte(rng.IntN(2)<<7)
		}
		p.cpu.BlockScales = make([]float32, ceilDiv(rows, 128)*ceilDiv(cols, 128))
		for i := range p.cpu.BlockScales {
			p.cpu.BlockScales[i] = float32(rng.IntN(16)+1) / 256
		}
		p.scale = invariantAllocation[float32](t, dev, len(p.cpu.BlockScales))
		invariantCheck(t, p.scale.CopyFromHost(p.cpu.BlockScales))
	case QuantBF16:
		p.cpu.Data = make([]byte, rows*cols*2)
		for i := 0; i < len(p.cpu.Data); i += 2 {
			binary.LittleEndian.PutUint16(p.cpu.Data[i:], F32ToBF16(float32(rng.IntN(4097)-2048)/2048))
		}
	default:
		t.Fatalf("unsupported fixture weight format %s", format)
	}
	p.weight = invariantAllocation[byte](t, dev, len(p.cpu.Data))
	invariantCheck(t, p.weight.CopyFromHost(p.cpu.Data))
	for token := range p.input {
		p.values[token] = make([]float32, cols)
		for i := range p.values[token] {
			p.values[token][i] = float32(rng.IntN(4097)-2048) / 2048
		}
		p.input[token] = invariantAllocation[float32](t, dev, cols)
		invariantCheck(t, p.input[token].CopyFromHost(p.values[token]))
		p.base[token] = invariantAllocation[float32](t, dev, rows)
		p.pair[token] = invariantAllocation[float32](t, dev, rows)
	}
	return p
}
