package afmoe

import (
	_ "embed"
	"errors"
	"fmt"

	rawlt "github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

//go:embed afmoe_prefill_lt.cu
var afmoePrefillLTCUDA string

// afmoePrefillLT projects token tiles on the default stream used by eager
// prefill. Captured decode graphs continue to use the existing kernels.
type afmoePrefillLT struct {
	dev         *cuda.Device
	engine      *cublaslt.Engine
	mod         driver.Module
	pack, round driver.Function
	input       deviceWeight
}

func newAfmoePrefillLT(dev *cuda.Device, elements int) (res *afmoePrefillLT, err error) {
	lt := &afmoePrefillLT{dev: dev}
	defer func() {
		if err != nil {
			if cerr := lt.Close(); cerr != nil {
				res, err = lt, errors.Join(err, cerr)
			}
		}
	}()
	lt.engine, err = cublaslt.NewEngine(dev, cublaslt.WithWorkspaceBytes(4<<20))
	if err != nil {
		return nil, fmt.Errorf("initialize AFMoE cuBLASLt: %w", err)
	}
	lt.input, err = allocWeight(dev, elements, weightBF16)
	if err != nil {
		return nil, fmt.Errorf("allocate AFMoE FP32-to-BF16 staging: %w", err)
	}
	compiled, err := nvrtc.Compile(afmoePrefillLTCUDA, nvrtc.WithName("afmoe_prefill_lt.cu"), nvrtc.WithDeviceArch(dev))
	if err != nil {
		return nil, fmt.Errorf("compile AFMoE cuBLASLt conversion: %w", releaseErrorOwner(err))
	}
	lt.mod, err = compiled.Load(dev)
	if err != nil {
		return nil, fmt.Errorf("load AFMoE cuBLASLt conversion: %w", releaseErrorOwner(err))
	}
	if err = dev.WithContext(func() error {
		var err error
		lt.pack, err = lt.mod.Function("AFMoEPrefillPackBF16")
		if err != nil {
			return err
		}
		lt.round, err = lt.mod.Function("AFMoEPrefillRoundBF16")
		return err
	}); err != nil {
		return nil, fmt.Errorf("resolve AFMoE cuBLASLt conversion: %w", err)
	}
	return lt, nil
}

func (lt *afmoePrefillLT) Close() error {
	if lt == nil {
		return nil
	}
	if lt.engine != nil {
		if err := lt.engine.Close(); err != nil {
			return err
		}
		lt.engine = nil
	}
	if lt.mod != 0 {
		if err := lt.dev.WithContext(lt.mod.Close); err != nil {
			return err
		}
		lt.mod = 0
	}
	return lt.input.release()
}

func (lt *afmoePrefillLT) packInput(x cuda.Slice[float32], emit afmoeKernelEmitter) error {
	buf := lt.input.buf.(cuda.Slice[uint16])
	n := x.Len()
	if n < 1 || n > buf.Len() || lt.pack == 0 {
		return fmt.Errorf("AFMoE cuBLASLt staging: invalid input length %d or conversion kernel", n)
	}
	return emit(cuda.RawKernel(lt.pack).Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1), x, buf, int32(n))
}

func (lt *afmoePrefillLT) project(w deviceWeight, out cuda.Slice[float32], rows, cols, tokens int, emit afmoeKernelEmitter) error {
	mat, err := afmoeBF16Matrix(w, lt.dev, rows*cols)
	if err != nil {
		return err
	}
	if out.Len() != tokens*rows || lt.round == 0 {
		return fmt.Errorf("AFMoE cuBLASLt projection: invalid output or conversion kernel")
	}
	// Column-major Y transpose = W transpose times X in row-major storage.
	if err := lt.engine.MatMulRaw(nil, cublaslt.MatMulConfig{
		ComputeType: rawlt.Compute32F,
		ScaleType:   rawlt.R32F, AType: rawlt.R16BF, BType: rawlt.R16BF, DType: rawlt.R32F,
		TransA: true, Alpha: 1,
	}, mat.Ptr(), cols, rows, cols, lt.input.Ptr(), cols, tokens, cols, out.Ptr(), rows, tokens, rows); err != nil {
		return fmt.Errorf("AFMoE cuBLASLt projection: %w", err)
	}
	n := out.Len()
	return emit(cuda.RawKernel(lt.round).Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1), out, int32(n))
}

func (d *afmoeDecoder) linear4Prefill(w [4]deviceWeight, in cuda.Slice[float32], out [4]cuda.Slice[float32], rows [4]int, cols, tokens int, emit afmoeKernelEmitter) error {
	if d.lt == nil || tokens == 1 {
		return d.linear4Tokens(w, in, out, rows, cols, tokens, emit)
	}
	if err := d.lt.packInput(in, emit); err != nil {
		return err
	}
	for i, mat := range w {
		if err := d.lt.project(mat, out[i], rows[i], cols, tokens, emit); err != nil {
			return err
		}
	}
	return nil
}

func (d *afmoeDecoder) linearPrefill(w deviceWeight, in, out cuda.Slice[float32], rows, cols, tokens int, emit afmoeKernelEmitter) error {
	if d.lt == nil || tokens == 1 {
		return d.linearTokens(w, in, out, rows, cols, tokens, emit)
	}
	if err := d.lt.packInput(in, emit); err != nil {
		return err
	}
	return d.lt.project(w, out, rows, cols, tokens, emit)
}
