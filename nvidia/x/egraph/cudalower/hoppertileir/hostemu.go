package hoppertileir

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func encodeTypedBytes(dt cudalower.DType, vals []float32) []byte {
	switch dt {
	case cudalower.BF16:
		b := make([]byte, 2*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint16(b[2*i:], cudadtype.BF16bits(v))
		}
		return b
	case cudalower.E4M3:
		b := make([]byte, len(vals))
		for i, v := range vals {
			b[i] = cudadtype.E4M3bits(v)
		}
		return b
	default:
		b := make([]byte, 4*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
		}
		return b
	}
}

func decodeTypedBytes(dt cudalower.DType, raw []byte) []float32 {
	switch dt {
	case cudalower.BF16:
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = cudadtype.BF16frombits(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out
	case cudalower.E4M3:
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = cudadtype.E4M3frombits(b)
		}
		return out
	default:
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out
	}
}

// runRowKernelHostEmu runs k's CUDA C++, as cudalower emits it, under
// cudahostemu on rows rows and returns each output by name.
func runRowKernelHostEmu(ctx context.Context, k cudalower.RowKernel, inputs map[string][]float32, rows int) (map[string][]float32, error) {
	dtype := func(t cudalower.RowTensor) cudalower.DType {
		if t.DType == 0 {
			return cudalower.F32
		}
		return t.DType
	}
	var argNames []string
	var cbufs []cudahostemu.Buffer
	seen := make(map[string]bool)
	for _, in := range k.Inputs {
		buf := in.BufferName()
		if seen[buf] {
			continue
		}
		seen[buf] = true
		dt := dtype(in)
		argNames = append(argNames, buf)
		cbufs = append(cbufs, cudahostemu.Buffer{Name: buf, CType: dt.CType(), Data: encodeTypedBytes(dt, inputs[buf])})
	}
	for _, o := range k.Outputs {
		dt := dtype(o)
		argNames = append(argNames, o.Name)
		cbufs = append(cbufs, cudahostemu.Buffer{Name: o.Name, CType: dt.CType(), Data: make([]byte, rows*k.D*dt.Bits()/8)})
	}
	src, err := k.CUDA()
	if err != nil {
		return nil, err
	}
	grid, block := k.Grid(rows)
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), 0, %s, %d, %s)",
		grid[0], grid[1], grid[2], block[0], block[1], block[2], k.Name, rows, strings.Join(argNames, ", "))

	dir, err := os.MkdirTemp("", "hoppertileir-emu-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	res, err := cudahostemu.Run(ctx, dir, cudahostemu.Program{
		Source:  cudalower.Prelude + src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   strings.Fields(os.Getenv("EG_EMU_FLAGS")),
	})
	if err != nil {
		return nil, err
	}
	outs := make(map[string][]float32, len(k.Outputs))
	for _, o := range k.Outputs {
		outs[o.Name] = decodeTypedBytes(dtype(o), res[o.Name])
	}
	return outs, nil
}
