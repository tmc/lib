//go:build !linux

package vmmarena

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func defaultBackend(device int) (Backend, error) {
	return nil, fmt.Errorf("vmmarena: device %d: %w", device, cuda.ErrUnsupported)
}

type unsupportedAddressRangeProber struct{}

func defaultAddressRangeProber() AddressRangeProber {
	return unsupportedAddressRangeProber{}
}

func (unsupportedAddressRangeProber) AddressRange(driver.DevicePtr) (driver.DevicePtr, uint64, error) {
	return 0, 0, fmt.Errorf("vmmarena: address range probe: %w", cuda.ErrUnsupported)
}
