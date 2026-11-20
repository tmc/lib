package nvrtc

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type CompiledModule struct{}
type options struct{}
type Option func(*options)

func Compile(src string, opts ...Option) (*CompiledModule, error)       { return nil, nil }
func (cm *CompiledModule) Load(dev *cuda.Device) (driver.Module, error) { return 0, nil }
