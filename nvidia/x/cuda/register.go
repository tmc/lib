package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// Flags for host-memory registration via [driver.MemHostRegister].
const (
	HostRegisterPortable  uint32 = 0x01 // CU_MEMHOSTREGISTER_PORTABLE
	HostRegisterDeviceMap uint32 = 0x02 // CU_MEMHOSTREGISTER_DEVICEMAP
	HostRegisterReadOnly  uint32 = 0x08 // CU_MEMHOSTREGISTER_READ_ONLY
)

// RegisterHost registers host with cuMemHostRegister and returns the device
// view of it from cuMemHostGetDevicePointer. flags must include
// [HostRegisterDeviceMap].
//
// The returned slice owns the registration, not the memory: Free through any
// alias unregisters the range and leaves host mapped. No device memory is
// allocated, so no [Tracker] is charged. host must not be Go heap memory (it
// is typically a file mapping from syscall.Mmap), and it must stay mapped
// until Free returns.
func RegisterHost(dev *Device, host []byte, flags uint32) (Slice[byte], error) {
	if dev == nil {
		return Slice[byte]{}, errors.New("cudamem: nil registration device")
	}
	return registerHost(dev, host, flags, dev.WithContext,
		driver.MemHostRegister, driver.MemHostGetDevicePointer, driver.MemHostUnregister)
}

func registerHost(dev *Device, host []byte, flags uint32,
	run func(func() error) error,
	register func(uintptr, uint, uint32) error,
	devicePointer func(uintptr, uint32) (driver.DevicePtr, error),
	unregister func(uintptr) error,
) (Slice[byte], error) {
	if len(host) == 0 {
		return Slice[byte]{}, errors.New("cudamem: register empty host range")
	}
	if flags&HostRegisterDeviceMap == 0 {
		return Slice[byte]{}, fmt.Errorf("cudamem: register flags 0x%x lack DEVICEMAP", flags)
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(host)))
	n := len(host)
	var ptr driver.DevicePtr
	err := run(func() error {
		if err := register(p, uint(n), flags); err != nil {
			return fmt.Errorf("cuMemHostRegister(%d bytes, flags 0x%x): %w", n, flags, err)
		}
		var err error
		if ptr, err = devicePointer(p, 0); err != nil {
			return errors.Join(fmt.Errorf("cuMemHostGetDevicePointer: %w", err), unregister(p))
		}
		return nil
	})
	runtime.KeepAlive(host)
	if err != nil {
		return Slice[byte]{}, fmt.Errorf("cudamem: register host: %w", err)
	}
	retained := host
	return Slice[byte]{ptr: ptr, len: n, cap: n, elemSize: 1,
		alloc: &allocation{ptr: ptr, bytes: uint64(n), device: dev,
			release: func(driver.DevicePtr) error {
				err := unregister(p)
				runtime.KeepAlive(retained)
				if err == nil {
					retained = nil
				}
				return err
			}}}, nil
}
