//go:build linux

package handoff

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// DefaultVMM returns a [VMM] backed by the Linux CUDA driver API via purego.
func DefaultVMM() VMM { return driverVMM{} }

type driverVMM struct{}

func (driverVMM) DeviceUUID(deviceOrdinal int) (string, error) {
	if err := cuda.Init(); err != nil {
		return "", err
	}
	dev, err := driver.DeviceGet(deviceOrdinal)
	if err != nil {
		return "", fmt.Errorf("cuDeviceGet(%d): %w", deviceOrdinal, err)
	}
	u, err := dev.Uuid()
	if err != nil {
		return "", fmt.Errorf("cuDeviceGetUuid(%d): %w", deviceOrdinal, err)
	}
	b := u.Bytes
	return fmt.Sprintf("GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
		b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
		b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]), nil
}

func (driverVMM) Granularity(deviceOrdinal int) (uint64, error) {
	if err := cuda.Init(); err != nil {
		return 0, err
	}
	prop := driver.MemAllocationProp{
		Type:                 driver.MemAllocationTypePinned,
		RequestedHandleTypes: driver.MemHandleTypePosixFileDescriptor,
		Location: driver.MemLocation{
			Type: driver.MemLocationTypeDevice,
			Id:   int32(deviceOrdinal),
		},
	}
	g, err := driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityRecommended)
	if err != nil {
		return 0, fmt.Errorf("cuMemGetAllocationGranularity(%d): %w", deviceOrdinal, err)
	}
	return uint64(g), nil
}

func (driverVMM) ImportPOSIXFD(fd int) (uint64, error) {
	if err := cuda.Init(); err != nil {
		return 0, err
	}
	h, err := driver.MemImportFromShareableHandle(uintptr(fd), driver.MemHandleTypePosixFileDescriptor)
	if err != nil {
		return 0, fmt.Errorf("cuMemImportFromShareableHandle: %w", err)
	}
	return h, nil
}

func (driverVMM) AddressReserve(size, alignment, requestedBaseVA uint64) (uint64, error) {
	if err := cuda.Init(); err != nil {
		return 0, err
	}
	ptr, err := driver.DevicePtr(requestedBaseVA).MemAddressReserve(uint(size), uint(alignment), 0)
	if err != nil {
		return 0, fmt.Errorf("cuMemAddressReserve(size=%d, align=%d, hint=%#x): %w", size, alignment, requestedBaseVA, err)
	}
	return uint64(ptr), nil
}

func (driverVMM) Map(va, size, handle uint64) error {
	if err := cuda.Init(); err != nil {
		return err
	}
	if err := driver.DevicePtr(va).MemMap(uint(size), 0, handle, 0); err != nil {
		return fmt.Errorf("cuMemMap(va=%#x, size=%d): %w", va, size, err)
	}
	return nil
}

func (driverVMM) SetAccess(va, size uint64, deviceOrdinal int, access SlabAccess) error {
	if err := cuda.Init(); err != nil {
		return err
	}
	flags := driver.MemAccessFlagsProtRead
	if access == AccessReadWrite {
		flags = driver.MemAccessFlagsProtReadwrite
	}
	desc := driver.MemAccessDesc{
		Location: driver.MemLocation{
			Type: driver.MemLocationTypeDevice,
			Id:   int32(deviceOrdinal),
		},
		Flags: flags,
	}
	if err := driver.DevicePtr(va).MemSetAccess(uint(size), &desc, 1); err != nil {
		return fmt.Errorf("cuMemSetAccess(va=%#x, size=%d, access=%s): %w", va, size, access, err)
	}
	return nil
}

func (driverVMM) Unmap(va, size uint64) error {
	if err := cuda.Init(); err != nil {
		return err
	}
	if err := driver.DevicePtr(va).MemUnmap(uint(size)); err != nil {
		return fmt.Errorf("cuMemUnmap(va=%#x, size=%d): %w", va, size, err)
	}
	return nil
}

func (driverVMM) AddressFree(va, size uint64) error {
	if err := cuda.Init(); err != nil {
		return err
	}
	if err := driver.DevicePtr(va).MemAddressFree(uint(size)); err != nil {
		return fmt.Errorf("cuMemAddressFree(va=%#x, size=%d): %w", va, size, err)
	}
	return nil
}

func (driverVMM) ReleaseHandle(handle uint64) error {
	if err := cuda.Init(); err != nil {
		return err
	}
	if err := driver.MemRelease(handle); err != nil {
		return fmt.Errorf("cuMemRelease: %w", err)
	}
	return nil
}
