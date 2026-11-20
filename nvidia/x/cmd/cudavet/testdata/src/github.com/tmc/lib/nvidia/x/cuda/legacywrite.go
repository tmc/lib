package cuda

import "github.com/tmc/lib/nvidia/driver"

func (d *Device) NewStreamWithFlags(flags driver.StreamFlags) (*Stream, error) { return nil, nil }

func (s Slice[T]) CopyFromHost(src []T) error { return nil }
