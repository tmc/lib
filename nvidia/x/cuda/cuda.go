package cuda

import (
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

var (
	initMu sync.Mutex
	inited bool
	initFn = func() error { return driver.Init(0) }
)

// Init initializes the CUDA driver API. Calling Init multiple times is safe;
// once initialization succeeds, subsequent calls return nil without calling
// the driver again. If initialization fails, a later call retries. Most
// functions in this package call Init automatically if it has not already
// been called.
func Init() error {
	initMu.Lock()
	defer initMu.Unlock()
	if inited {
		return nil
	}
	if err := initFn(); err != nil {
		return fmt.Errorf("cuda: init: %w", err)
	}
	inited = true
	return nil
}

// DeviceCount returns the number of compute-capable CUDA devices available on the system.
func DeviceCount() (int, error) {
	if err := Init(); err != nil {
		return 0, err
	}
	count, err := driver.DeviceGetCount()
	if err != nil {
		return 0, fmt.Errorf("cuda: get device count: %w", err)
	}
	return count, nil
}

// Devices returns a list of all available CUDA devices on the system.
func Devices() ([]*Device, error) {
	count, err := DeviceCount()
	if err != nil {
		return nil, err
	}
	return openDevices(count, NewDevice, (*Device).Close)
}

// openDevices opens devices 0 through n-1. If any open fails, it closes the
// devices already opened and returns the open error joined with any close
// errors.
func openDevices(n int, open func(int) (*Device, error), closeDev func(*Device) error) ([]*Device, error) {
	devs := make([]*Device, 0, n)
	for i := 0; i < n; i++ {
		d, err := open(i)
		if err != nil {
			errs := []error{err}
			for _, d := range devs {
				if cerr := closeDev(d); cerr != nil {
					errs = append(errs, cerr)
				}
			}
			return nil, errors.Join(errs...)
		}
		devs = append(devs, d)
	}
	return devs, nil
}
