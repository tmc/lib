//go:build linux

package vmmarena

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type fabricState int

const (
	fabricUnprobed fabricState = iota
	fabricSupported
	fabricUnsupported
)

type cudaBackend struct {
	mu          sync.Mutex
	device      int
	dev         *cuda.Device
	rawDev      driver.Device
	granularity uint64
	fabric      fabricState
}

func defaultBackend(device int) (Backend, error) {
	cdev, err := cuda.NewDevice(device)
	if err != nil {
		return nil, fmt.Errorf("vmmarena: open cuda device %d: %w", device, err)
	}
	raw := cdev.Raw()

	vmmSupp, err := raw.Attribute(driver.DevAttrVirtualMemoryManagementSupported)
	if err != nil {
		_ = cdev.Close()
		return nil, fmt.Errorf("vmmarena: query VMM attribute on device %d: %w", device, err)
	}
	if vmmSupp == 0 {
		_ = cdev.Close()
		return nil, fmt.Errorf("vmmarena: device %d VMM: %w", device, cuda.ErrUnsupported)
	}

	b := &cudaBackend{
		device: device,
		dev:    cdev,
		rawDev: raw,
		fabric: fabricUnprobed,
	}
	if fabSupp, err := raw.Attribute(driver.DevAttrHandleTypeFabricSupported); err == nil && fabSupp == 0 {
		b.fabric = fabricUnsupported
	}

	prop := b.allocProp(0)
	var gran uint
	err = cdev.WithContext(func() error {
		var err error
		gran, err = driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityMinimum)
		return err
	})
	if err != nil {
		_ = cdev.Close()
		return nil, fmt.Errorf("vmmarena: cuMemGetAllocationGranularity: %w", err)
	}
	if gran == 0 {
		_ = cdev.Close()
		return nil, errors.New("vmmarena: cuMemGetAllocationGranularity returned 0")
	}
	b.granularity = uint64(gran)
	return b, nil
}

func (b *cudaBackend) withContext(fn func() error) error {
	b.mu.Lock()
	dev := b.dev
	b.mu.Unlock()
	if dev == nil {
		return errors.New("vmmarena: backend is closed")
	}
	return dev.WithContext(fn)
}

func (b *cudaBackend) Close() error {
	b.mu.Lock()
	dev := b.dev
	b.dev = nil
	b.mu.Unlock()
	if dev == nil {
		return nil
	}
	return dev.Close()
}

func (b *cudaBackend) allocProp(handleType driver.MemAllocationHandleType) driver.MemAllocationProp {
	prop := driver.MemAllocationProp{
		Type:                 driver.MemAllocationTypePinned,
		RequestedHandleTypes: handleType,
		Location: driver.MemLocation{
			Type: driver.MemLocationTypeDevice,
			Id:   int32(b.rawDev),
		},
	}
	setGPUDirectRDMACapable(&prop)
	return prop
}

func (b *cudaBackend) Granularity() (uint64, error) {
	return b.granularity, nil
}

func (b *cudaBackend) Reserve(totalBytes uint64) (driver.DevicePtr, error) {
	rounded, err := roundUpPow2(totalBytes, b.granularity)
	if err != nil {
		return 0, err
	}
	var base driver.DevicePtr
	err = b.withContext(func() error {
		var err error
		base, err = driver.DevicePtr(0).MemAddressReserve(uint(rounded), uint(b.granularity), 0)
		return err
	})
	if err != nil {
		return 0, fmt.Errorf("cuMemAddressReserve(%d): %w", rounded, err)
	}
	return base, nil
}

func (b *cudaBackend) Allocate(va driver.DevicePtr, size uint64) (uint64, error) {
	if size%b.granularity != 0 {
		return 0, fmt.Errorf("size %d is not a multiple of granularity %d", size, b.granularity)
	}

	b.mu.Lock()
	fab := b.fabric
	b.mu.Unlock()

	var handle uint64
	err := b.withContext(func() error {
		if fab != fabricUnsupported {
			prop := b.allocProp(driver.MemHandleTypeFabric)
			h, createErr := driver.MemCreate(uint(size), &prop, 0)
			if createErr == nil {
				handle = h
				if fab == fabricUnprobed {
					b.mu.Lock()
					b.fabric = fabricSupported
					b.mu.Unlock()
				}
			} else if fab == fabricUnprobed && (errors.Is(createErr, driver.ErrNotSupported) || errors.Is(createErr, driver.ErrNotPermitted)) {
				b.mu.Lock()
				b.fabric = fabricUnsupported
				b.mu.Unlock()
			} else {
				return fmt.Errorf("cuMemCreate(fabric, %d): %w", size, createErr)
			}
		}

		if handle == 0 {
			prop := b.allocProp(0)
			var err error
			handle, err = driver.MemCreate(uint(size), &prop, 0)
			if err != nil {
				return fmt.Errorf("cuMemCreate(%d): %w", size, err)
			}
		}

		if err := va.MemMap(uint(size), 0, handle, 0); err != nil {
			_ = driver.MemRelease(handle)
			handle = 0
			return fmt.Errorf("cuMemMap(0x%x, %d): %w", uint64(va), size, err)
		}

		desc := driver.MemAccessDesc{
			Location: driver.MemLocation{
				Type: driver.MemLocationTypeDevice,
				Id:   int32(b.rawDev),
			},
			Flags: driver.MemAccessFlagsProtReadwrite,
		}
		if err := va.MemSetAccess(uint(size), &desc, 1); err != nil {
			_ = va.MemUnmap(uint(size))
			_ = driver.MemRelease(handle)
			handle = 0
			return fmt.Errorf("cuMemSetAccess(0x%x, %d): %w", uint64(va), size, err)
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return handle, nil
}

func (b *cudaBackend) Deallocate(va driver.DevicePtr, size uint64, handle uint64) error {
	return b.withContext(func() error {
		return errors.Join(va.MemUnmap(uint(size)), driver.MemRelease(handle))
	})
}

func (b *cudaBackend) ReleaseReserve(base driver.DevicePtr, totalBytes uint64) error {
	return b.withContext(func() error {
		return base.MemAddressFree(uint(totalBytes))
	})
}

func (b *cudaBackend) ExportDMABuf(base driver.DevicePtr, size uint64) (int, error) {
	var fd32 int32 = -1
	err := b.withContext(func() error {
		var pin runtime.Pinner
		pin.Pin(&fd32)
		defer pin.Unpin()
		return base.MemGetHandleForAddressRange(
			unsafe.Pointer(&fd32),
			uint(size),
			driver.MemRangeHandleTypeDmaBufFd,
			0,
		)
	})
	if err != nil {
		if errors.Is(err, driver.ErrNotSupported) {
			return -1, fmt.Errorf("cuMemGetHandleForAddressRange(dmabuf): %w", cuda.ErrUnsupported)
		}
		return -1, fmt.Errorf("cuMemGetHandleForAddressRange(dmabuf): %w", err)
	}
	if fd32 < 0 {
		return -1, fmt.Errorf("cuMemGetHandleForAddressRange returned invalid fd %d", fd32)
	}
	return int(fd32), nil
}

type cudaAddressRangeProber struct{}

func defaultAddressRangeProber() AddressRangeProber {
	return cudaAddressRangeProber{}
}

func (cudaAddressRangeProber) AddressRange(ptr driver.DevicePtr) (driver.DevicePtr, uint64, error) {
	base, size, err := ptr.MemGetAddressRange()
	if err != nil {
		return 0, 0, fmt.Errorf("cuMemGetAddressRange(0x%x): %w", uint64(ptr), err)
	}
	return base, uint64(size), nil
}
