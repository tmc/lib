package cuda

import (
	"time"

	"github.com/tmc/lib/nvidia/driver"
)

func (d *Device) NewEventWithFlags(flags driver.EventFlags) (*Event, error) { return nil, nil }
func (e *Event) ElapsedSince(start *Event) (time.Duration, error)           { return 0, nil }
