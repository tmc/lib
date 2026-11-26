package afmoe

import (
	_ "embed"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//go:embed afmoe_moe_fp8.cu
var afmoeFP8CUDA string

func fp8ExpertMatrix(w deviceWeight, dev *cuda.Device, rows, cols int) (cuda.Slice[uint8], error) {
	n, err := fp8MatrixBytes(rows, cols)
	s, ok := w.buf.(cuda.Slice[uint8])
	if err != nil || !ok || w.dtype != weightFP8 || s.Len() != n || s.Ptr() == 0 || s.Device() != dev {
		return cuda.Slice[uint8]{}, fmt.Errorf("invalid FP8 expert matrix, shape or device")
	}
	return s, nil
}

func (m *afmoeMoEKernels) loadFP8Experts(dev *cuda.Device) error {
	compiled, err := nvrtc.Compile(afmoeFP8CUDA, nvrtc.WithName("afmoe_moe_fp8.cu"),
		nvrtc.WithDeviceArch(dev), afmoeTileHeader())
	if err != nil {
		return fmt.Errorf("compile AFMoE FP8 experts: %w", releaseErrorOwner(err))
	}
	m.fp8Module, err = compiled.Load(dev)
	if err != nil {
		return fmt.Errorf("load AFMoE FP8 experts: %w", releaseErrorOwner(err))
	}
	return dev.WithContext(func() error {
		for _, k := range []struct {
			name string
			fn   *driver.Function
		}{
			{"AFMoESelectedGateUpFP8", &m.selectedGateFn},
			{"AFMoESelectedDownFP8", &m.selectedDownFn},
			{"AFMoESelectedGateUpTokensFP8", &m.selectedGateTokensFn},
			{"AFMoESelectedDownTokensFP8", &m.selectedDownTokensFn},
		} {
			fn, err := m.fp8Module.Function(k.name)
			if err != nil {
				return fmt.Errorf("resolve %s: %w", k.name, err)
			}
			if fn == 0 {
				return fmt.Errorf("resolve %s: zero function", k.name)
			}
			*k.fn = fn
		}
		return nil
	})
}
