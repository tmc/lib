//go:build linux

package vmmarena

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"syscall"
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
	cudaCleanup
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
	fail := func(err error) (Backend, error) {
		if closeErr := cdev.Close(); closeErr != nil {
			return &cudaBackend{dev: cdev}, errors.Join(err, fmt.Errorf("vmmarena: close device: %w", closeErr))
		}
		return nil, err
	}
	raw := cdev.Raw()

	vmmSupp, err := raw.Attribute(driver.DevAttrVirtualMemoryManagementSupported)
	if err != nil {
		return fail(fmt.Errorf("vmmarena: query VMM attribute on device %d: %w", device, err))
	}
	if vmmSupp == 0 {
		return fail(fmt.Errorf("vmmarena: device %d VMM: %w", device, cuda.ErrUnsupported))
	}

	b := &cudaBackend{
		cudaCleanup: cudaCleanup{
			withContext: cdev.WithContext,
			unmap:       driver.DevicePtr.MemUnmap,
			release:     driver.MemRelease,
			free:        driver.DevicePtr.MemAddressFree,
		},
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
		return fail(fmt.Errorf("vmmarena: cuMemGetAllocationGranularity: %w", err))
	}
	if gran == 0 {
		return fail(errors.New("vmmarena: cuMemGetAllocationGranularity returned 0"))
	}
	b.granularity = uint64(gran)
	return b, nil
}

func (b *cudaBackend) Close() error {
	// Device.Close retains its context on failure for a later retry.
	return b.dev.Close()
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
	var reserved bool
	err = b.withContext(func() error {
		var err error
		base, err = driver.DevicePtr(0).MemAddressReserve(uint(rounded), uint(b.granularity), 0)
		reserved = err == nil
		return err
	})
	if err != nil {
		err = fmt.Errorf("cuMemAddressReserve(%d): %w", rounded, err)
		if reserved {
			err = b.rollbackReserve(base, rounded, err)
		}
		return 0, err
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
	rec := liveAlloc{va: va, size: size, unmapped: true}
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

		rec.handle = handle
		if err := va.MemMap(uint(size), 0, handle, 0); err != nil {
			return fmt.Errorf("cuMemMap(0x%x, %d): %w", uint64(va), size, err)
		}
		rec.unmapped = false

		desc := driver.MemAccessDesc{
			Location: driver.MemLocation{
				Type: driver.MemLocationTypeDevice,
				Id:   int32(b.rawDev),
			},
			Flags: driver.MemAccessFlagsProtReadwrite,
		}
		if err := va.MemSetAccess(uint(size), &desc, 1); err != nil {
			return fmt.Errorf("cuMemSetAccess(0x%x, %d): %w", uint64(va), size, err)
		}
		return nil
	})
	if err != nil {
		if rec.handle != 0 {
			err = b.rollbackAllocation(rec, err)
		}
		return 0, err
	}
	return handle, nil
}

func (b *cudaBackend) ExportDMABuf(base driver.DevicePtr, size uint64) (int, error) {
	var fd32 int32 = -1
	var exported bool
	err := b.withContext(func() error {
		var pin runtime.Pinner
		pin.Pin(&fd32)
		defer pin.Unpin()
		err := base.MemGetHandleForAddressRange(
			unsafe.Pointer(&fd32),
			uint(size),
			driver.MemRangeHandleTypeDmaBufFd,
			0,
		)
		exported = err == nil
		return err
	})
	if err != nil {
		if exported && fd32 >= 0 {
			err = errors.Join(err, syscall.Close(int(fd32)))
		} else if errors.Is(err, driver.ErrNotSupported) {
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
