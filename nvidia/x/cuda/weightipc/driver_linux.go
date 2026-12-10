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
	devices map[int]*cuda.Device
	owners  map[DevicePtr]int // device ordinal that owns each live pointer
}

var (
	defaultCUDAOnce sync.Once
	defaultCUDADrv  *cudaDriver
)

func defaultDriver() Driver {
	defaultCUDAOnce.Do(func() {
		defaultCUDADrv = &cudaDriver{
			devices: make(map[int]*cuda.Device),
			owners:  make(map[DevicePtr]int),
		}
	})
	return defaultCUDADrv
}

// device returns the cached device for ordinal, opening it on first use.
// The device retains its primary context once, for the life of the process.
func (d *cudaDriver) device(ordinal int) (*cuda.Device, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if dev, ok := d.devices[ordinal]; ok {
		return dev, nil
	}
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return nil, fmt.Errorf("weightipc: open cuda device %d: %w", ordinal, err)
	}
	d.devices[ordinal] = dev
	return dev, nil
}

// withDevice runs fn with ordinal's primary context current on this thread.
func (d *cudaDriver) withDevice(ordinal int, fn func(driver.Device) error) error {
	dev, err := d.device(ordinal)
	if err != nil {
		return err
	}
	return dev.WithContext(func() error { return fn(dev.Raw()) })
}

// withPtr runs fn in the context of the device that owns ptr. Pointers this
// driver did not create run in the lowest-ordinal open device's context.
func (d *cudaDriver) withPtr(ptr DevicePtr, fn func() error) error {
	d.mu.Lock()
	ordinal, ok := d.owners[ptr]
	if !ok {
		first := -1
		for o := range d.devices {
			if first < 0 || o < first {
				first = o
			}
		}
		ordinal, ok = first, first >= 0
	}
	var dev *cuda.Device
	if ok {
		dev = d.devices[ordinal]
	}
	d.mu.Unlock()
	if dev == nil {
		return fn()
	}
	return dev.WithContext(fn)
}

func (d *cudaDriver) own(ptr DevicePtr, ordinal int) {
	d.mu.Lock()
	d.owners[ptr] = ordinal
	d.mu.Unlock()
}

func (d *cudaDriver) disown(ptr DevicePtr) {
	d.mu.Lock()
	delete(d.owners, ptr)
	d.mu.Unlock()
}

func (d *cudaDriver) DeviceUUID(device int) (string, error) {
	var uuid string
	err := d.withDevice(device, func(dev driver.Device) error {
		u, err := dev.Uuid()
		if err != nil {
			return fmt.Errorf("weightipc: cuDeviceGetUuid(%d): %w", device, err)
		}
		b := u.Bytes
		uuid = fmt.Sprintf("GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
			b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
			b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15])
		return nil
	})
	return uuid, err
}

func (d *cudaDriver) VMMGranularity(device int) (int64, error) {
	var gran int64
	err := d.withDevice(device, func(dev driver.Device) error {
		prop := vmmAllocProp(dev)
		g, err := driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityMinimum)
		if err != nil {
			return fmt.Errorf("weightipc: cuMemGetAllocationGranularity: %w", err)
		}
		if g == 0 {
			return errors.New("weightipc: cuMemGetAllocationGranularity returned 0")
		}
		gran = int64(g)
		return nil
	})
	return gran, err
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

func (d *cudaDriver) CreateVMM(device int, size int64) (handle uint64, fd int, ptr DevicePtr, err error) {
	fd = -1
	err = d.withDevice(device, func(dev driver.Device) error {
		prop := vmmAllocProp(dev)
		h, err := driver.MemCreate(uint(size), &prop, 0)
		if err != nil {
			return fmt.Errorf("weightipc: cuMemCreate(%d): %w", size, err)
		}
		var fd32 int32 = -1
		var pin runtime.Pinner
		pin.Pin(&fd32)
		exportErr := driver.MemExportToShareableHandle(
			unsafe.Pointer(&fd32), h, driver.MemHandleTypePosixFileDescriptor, 0,
		)
		pin.Unpin()
		if exportErr != nil {
			_ = driver.MemRelease(h)
			return fmt.Errorf("weightipc: cuMemExportToShareableHandle: %w", exportErr)
		}
		if fd32 < 0 {
			_ = driver.MemRelease(h)
			return fmt.Errorf("weightipc: cuMemExportToShareableHandle returned invalid fd %d", fd32)
		}
		p, err := mapVMMHandle(dev, h, size, AccessReadWrite)
		if err != nil {
			_ = unix.Close(int(fd32))
			_ = driver.MemRelease(h)
			return err
		}
		handle, fd, ptr = h, int(fd32), p
		return nil
	})
	if err != nil {
		return 0, -1, 0, err
	}
	d.own(ptr, device)
	return handle, fd, ptr, nil
}

func (d *cudaDriver) ImportVMM(device int, fd int, size int64, access Access) (DevicePtr, error) {
	var ptr DevicePtr
	err := d.withDevice(device, func(dev driver.Device) error {
		handle, err := driver.MemImportFromShareableHandle(uintptr(fd), driver.MemHandleTypePosixFileDescriptor)
		if err != nil {
			return fmt.Errorf("weightipc: cuMemImportFromShareableHandle: %w", err)
		}
		p, mapErr := mapVMMHandle(dev, handle, size, access)
		relErr := driver.MemRelease(handle)
		if mapErr != nil {
			return mapErr
		}
		if relErr != nil {
			_ = driver.DevicePtr(p).MemUnmap(uint(size))
			_ = driver.DevicePtr(p).MemAddressFree(uint(size))
			return fmt.Errorf("weightipc: cuMemRelease(imported): %w", relErr)
		}
		ptr = p
		return nil
	})
	if err != nil {
		return 0, err
	}
	d.own(ptr, device)
	return ptr, nil
}

func (d *cudaDriver) UnmapVMM(ptr DevicePtr, size int64) error {
	dp := driver.DevicePtr(ptr)
	err := d.withPtr(ptr, func() error {
		return errors.Join(dp.MemUnmap(uint(size)), dp.MemAddressFree(uint(size)))
	})
	d.disown(ptr)
	return err
}

func (d *cudaDriver) ReleaseVMM(handle uint64) error {
	return d.withPtr(0, func() error { return driver.MemRelease(handle) })
}

func (d *cudaDriver) AllocIPC(device int, size int64) (DevicePtr, int64, IPCHandle, error) {
	var (
		ptr   DevicePtr
		bytes int64
		h     IPCHandle
	)
	err := d.withDevice(device, func(driver.Device) error {
		alloc, err := cuda.AllocPageAligned(size)
		if err != nil {
			return err
		}
		ih, err := cuda.ExportIPC(alloc.Ptr)
		if err != nil {
			_ = alloc.Ptr.Free()
			return err
		}
		ptr, bytes, h = DevicePtr(alloc.Ptr), alloc.AlignedBytes, IPCHandle(ih)
		return nil
	})
	if err != nil {
		return 0, 0, IPCHandle{}, err
	}
	d.own(ptr, device)
	return ptr, bytes, h, nil
}

func (d *cudaDriver) FreeIPC(ptr DevicePtr) error {
	err := d.withPtr(ptr, driver.DevicePtr(ptr).Free)
	d.disown(ptr)
	return err
}

func (d *cudaDriver) OpenIPC(device int, handle IPCHandle) (DevicePtr, error) {
	var ptr DevicePtr
	err := d.withDevice(device, func(driver.Device) error {
		p, err := cuda.OpenIPC(cuda.IPCHandle(handle))
		if err != nil {
			return err
		}
		ptr = DevicePtr(p)
		return nil
	})
	if err != nil {
		return 0, err
	}
	d.own(ptr, device)
	return ptr, nil
}

func (d *cudaDriver) CloseIPC(ptr DevicePtr) error {
	err := d.withPtr(ptr, func() error { return cuda.CloseIPC(driver.DevicePtr(ptr)) })
	d.disown(ptr)
	return err
}

func (d *cudaDriver) CopyHtoD(dst DevicePtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	return d.withPtr(dst, func() error { return driver.DevicePtr(dst).CopyFromHost(src) })
}

func (d *cudaDriver) CopyDtoH(dst []byte, src DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	return d.withPtr(src, func() error { return driver.DevicePtr(src).CopyToHost(dst) })
}
