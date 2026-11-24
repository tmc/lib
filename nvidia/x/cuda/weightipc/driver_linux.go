//go:build linux

package weightipc

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"golang.org/x/sys/unix"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type cudaDriver struct {
	mu      sync.Mutex
	devices map[int]driver.Device
}

var (
	defaultCUDAOnce sync.Once
	defaultCUDADrv  *cudaDriver
)

func defaultDriver() Driver {
	defaultCUDAOnce.Do(func() {
		defaultCUDADrv = &cudaDriver{
			devices: make(map[int]driver.Device),
		}
	})
	return defaultCUDADrv
}

func (d *cudaDriver) ensureDevice(ordinal int) (driver.Device, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if dev, ok := d.devices[ordinal]; ok {
		ctx, err := dev.PrimaryCtxRetain()
		if err != nil {
			return 0, fmt.Errorf("weightipc: retain primary ctx on device %d: %w", ordinal, err)
		}
		if err := ctx.SetCurrent(); err != nil {
			_ = dev.PrimaryCtxRelease()
			return 0, fmt.Errorf("weightipc: set current ctx on device %d: %w", ordinal, err)
		}
		return dev, nil
	}
	cdev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return 0, fmt.Errorf("weightipc: open cuda device %d: %w", ordinal, err)
	}
	raw := cdev.Raw()
	ctx, err := raw.PrimaryCtxRetain()
	if err != nil {
		_ = cdev.Close()
		return 0, fmt.Errorf("weightipc: retain primary ctx on device %d: %w", ordinal, err)
	}
	if err := ctx.SetCurrent(); err != nil {
		_ = raw.PrimaryCtxRelease()
		_ = cdev.Close()
		return 0, fmt.Errorf("weightipc: set current ctx on device %d: %w", ordinal, err)
	}
	d.devices[ordinal] = raw
	return raw, nil
}

func vmmAllocProp(dev driver.Device) driver.MemAllocationProp {
	return driver.MemAllocationProp{
		Type: driver.MemAllocationTypePinned,
		Location: driver.MemLocation{
			Type: driver.MemLocationTypeDevice,
			Id:   int32(dev),
		},
		RequestedHandleTypes: driver.MemHandleTypePosixFileDescriptor,
	}
}

func (d *cudaDriver) DeviceUUID(device int) (string, error) {
	dev, err := d.ensureDevice(device)
	if err != nil {
		return "", err
	}
	u, err := dev.Uuid()
	if err != nil {
		return "", fmt.Errorf("weightipc: cuDeviceGetUuid(%d): %w", device, err)
	}
	b := u.Bytes
	return fmt.Sprintf("GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
		b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
		b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]), nil
}

func (d *cudaDriver) VMMGranularity(device int) (int64, error) {
	dev, err := d.ensureDevice(device)
	if err != nil {
		return 0, err
	}
	prop := vmmAllocProp(dev)
	g, err := driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityMinimum)
	if err != nil {
		return 0, fmt.Errorf("weightipc: cuMemGetAllocationGranularity: %w", err)
	}
	if g == 0 {
		return 0, errors.New("weightipc: cuMemGetAllocationGranularity returned 0")
	}
	return int64(g), nil
}

func mapVMMHandle(dev driver.Device, handle uint64, size int64, access Access) (DevicePtr, error) {
	base, err := driver.DevicePtr(0).MemAddressReserve(uint(size), 0, 0)
	if err != nil {
		return 0, fmt.Errorf("weightipc: cuMemAddressReserve(%d): %w", size, err)
	}
	if err := base.MemMap(uint(size), 0, handle, 0); err != nil {
		_ = base.MemAddressFree(uint(size))
		return 0, fmt.Errorf("weightipc: cuMemMap(%d): %w", size, err)
	}
	flags := driver.MemAccessFlagsProtRead
	if access == AccessReadWrite {
		flags = driver.MemAccessFlagsProtReadwrite
	}
	desc := driver.MemAccessDesc{
		Location: driver.MemLocation{
			Type: driver.MemLocationTypeDevice,
			Id:   int32(dev),
		},
		Flags: flags,
	}
	if err := base.MemSetAccess(uint(size), &desc, 1); err != nil {
		_ = base.MemUnmap(uint(size))
		_ = base.MemAddressFree(uint(size))
		return 0, fmt.Errorf("weightipc: cuMemSetAccess(%d): %w", size, err)
	}
	return DevicePtr(base), nil
}

func (d *cudaDriver) CreateVMM(device int, size int64) (uint64, int, DevicePtr, error) {
	dev, err := d.ensureDevice(device)
	if err != nil {
		return 0, -1, 0, err
	}
	prop := vmmAllocProp(dev)
	handle, err := driver.MemCreate(uint(size), &prop, 0)
	if err != nil {
		return 0, -1, 0, fmt.Errorf("weightipc: cuMemCreate(%d): %w", size, err)
	}
	var fd32 int32 = -1
	var pin runtime.Pinner
	pin.Pin(&fd32)
	exportErr := driver.MemExportToShareableHandle(
		unsafe.Pointer(&fd32), handle, driver.MemHandleTypePosixFileDescriptor, 0,
	)
	pin.Unpin()
	if exportErr != nil {
		_ = driver.MemRelease(handle)
		return 0, -1, 0, fmt.Errorf("weightipc: cuMemExportToShareableHandle: %w", exportErr)
	}
	if fd32 < 0 {
		_ = driver.MemRelease(handle)
		return 0, -1, 0, fmt.Errorf("weightipc: cuMemExportToShareableHandle returned invalid fd %d", fd32)
	}
	ptr, err := mapVMMHandle(dev, handle, size, AccessReadWrite)
	if err != nil {
		_ = unix.Close(int(fd32))
		_ = driver.MemRelease(handle)
		return 0, -1, 0, err
	}
	return handle, int(fd32), ptr, nil
}

func (d *cudaDriver) ImportVMM(device int, fd int, size int64, access Access) (DevicePtr, error) {
	dev, err := d.ensureDevice(device)
	if err != nil {
		return 0, err
	}
	handle, err := driver.MemImportFromShareableHandle(uintptr(fd), driver.MemHandleTypePosixFileDescriptor)
	if err != nil {
		return 0, fmt.Errorf("weightipc: cuMemImportFromShareableHandle: %w", err)
	}
	ptr, mapErr := mapVMMHandle(dev, handle, size, access)
	relErr := driver.MemRelease(handle)
	if mapErr != nil {
		return 0, mapErr
	}
	if relErr != nil {
		_ = driver.DevicePtr(ptr).MemUnmap(uint(size))
		_ = driver.DevicePtr(ptr).MemAddressFree(uint(size))
		return 0, fmt.Errorf("weightipc: cuMemRelease(imported): %w", relErr)
	}
	return ptr, nil
}

func (d *cudaDriver) UnmapVMM(ptr DevicePtr, size int64) error {
	dp := driver.DevicePtr(ptr)
	return errors.Join(dp.MemUnmap(uint(size)), dp.MemAddressFree(uint(size)))
}

func (d *cudaDriver) ReleaseVMM(handle uint64) error {
	return driver.MemRelease(handle)
}

func (d *cudaDriver) AllocIPC(device int, size int64) (DevicePtr, int64, IPCHandle, error) {
	if _, err := d.ensureDevice(device); err != nil {
		return 0, 0, IPCHandle{}, err
	}
	alloc, err := cuda.AllocPageAligned(size)
	if err != nil {
		return 0, 0, IPCHandle{}, err
	}
	h, err := cuda.ExportIPC(alloc.Ptr)
	if err != nil {
		_ = alloc.Ptr.Free()
		return 0, 0, IPCHandle{}, err
	}
	return DevicePtr(alloc.Ptr), alloc.AlignedBytes, IPCHandle(h), nil
}

func (d *cudaDriver) FreeIPC(ptr DevicePtr) error {
	return driver.DevicePtr(ptr).Free()
}

func (d *cudaDriver) OpenIPC(device int, handle IPCHandle) (DevicePtr, error) {
	if _, err := d.ensureDevice(device); err != nil {
		return 0, err
	}
	ptr, err := cuda.OpenIPC(cuda.IPCHandle(handle))
	if err != nil {
		return 0, err
	}
	return DevicePtr(ptr), nil
}

func (d *cudaDriver) CloseIPC(ptr DevicePtr) error {
	return cuda.CloseIPC(driver.DevicePtr(ptr))
}

func (d *cudaDriver) CopyHtoD(dst DevicePtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	return driver.DevicePtr(dst).CopyFromHost(src)
}

func (d *cudaDriver) CopyDtoH(dst []byte, src DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	return driver.DevicePtr(src).CopyToHost(dst)
}
