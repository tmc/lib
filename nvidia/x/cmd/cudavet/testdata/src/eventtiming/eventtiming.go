package eventtiming

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func raw(end driver.Event) {
	start, _ := driver.NewEvent(driver.EventDisableTiming)
	_, _ = start.ElapsedTime(end) // want "event created with timing disabled cannot measure elapsed time"
}

func wrapped(d *cuda.Device, end *cuda.Event) {
	start, _ := d.NewEventWithFlags(driver.EventDisableTiming)
	_, _ = end.ElapsedSince(start) // want "event created with timing disabled cannot measure elapsed time"
}

func timed(end driver.Event) {
	start, _ := driver.NewEvent(driver.EventDefault)
	_, _ = start.ElapsedTime(end)
}

func reassigned(end driver.Event) {
	start, _ := driver.NewEvent(driver.EventDisableTiming)
	start, _ = driver.NewEvent(driver.EventDefault)
	_, _ = start.ElapsedTime(end)
}
