package cuda

import "github.com/tmc/lib/nvidia/driver"

type Description struct{}

func (d *Device) NewGreenStream(g driver.GreenCtx) (*Stream, error) { return nil, nil }
