package cuda

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// NotLocalized is the locality domain [LocalityDomain] and
// [Pool.LocalityDomain] report for memory not localized to a domain,
// which includes memory of a domain-0 request on a device with one domain.
const NotLocalized = -1

// localizedLocation returns the memory location of locality domain domain
// of the device with ordinal ordinal: MemLocationTypeDeviceLocalityDomain,
// with the device and domain in the location's localized member.
func localizedLocation(ordinal, domain int) (driver.MemLocation, error) {
	if ordinal < 0 || ordinal > math.MaxUint8 {
		return driver.MemLocation{}, fmt.Errorf("cudamem: device ordinal %d out of range for a localized location", ordinal)
	}
	if domain < 0 || domain > math.MaxUint8 {
		return driver.MemLocation{}, fmt.Errorf("cudamem: locality domain %d out of range", domain)
	}
	loc := driver.MemLocation{Type: driver.MemLocationTypeDeviceLocalityDomain}
	l := loc.Localized()
	l.DeviceId, l.LocalityDomainId = uint8(ordinal), uint8(domain)
	return loc, nil
}

// localizedProp returns the cuMemCreate properties for pinned memory in
// locality domain domain of device ordinal.
func localizedProp(ordinal, domain int) (driver.MemAllocationProp, error) {
	loc, err := localizedLocation(ordinal, domain)
	if err != nil {
		return driver.MemAllocationProp{}, err
	}
	return driver.MemAllocationProp{Type: driver.MemAllocationTypePinned, Location: loc}, nil
}

// roundUp returns n rounded up to a multiple of g, or an error if that
// overflows.
func roundUp(n, g uint64) (uint64, error) {
	if g == 0 {
		return 0, errors.New("cudamem: zero allocation granularity")
	}
	r := (n + g - 1) / g * g
	if r < n {
		return 0, fmt.Errorf("cudamem: %d bytes overflow when rounded to %d", n, g)
	}
	return r, nil
}

// AllocLocalized allocates length elements of T in locality domain domain
// of dev, through the virtual memory management API: cuMemCreate with
// MemLocationTypeDeviceLocalityDomain, mapped read-write for dev. The
// physical allocation is rounded up to the driver's minimum granularity
// for the location; the slice holds length elements.
//
// On a device with one domain, domain 0 gives ordinary device memory,
// which [LocalityDomain] reports as [NotLocalized]. A driver without
// locality domains refuses the location. The slice is released by
// [Slice.Free]; it has no stream-ordered free.
func AllocLocalized[T any](dev *Device, domain, length int) (Slice[T], error) {
	if dev == nil {
		return Slice[T]{}, errors.New("cudamem: nil allocation device")
	}
	if length <= 0 {
		return Slice[T]{}, fmt.Errorf("cudamem: localized allocation of %d elements", length)
	}
	prop, err := localizedProp(dev.Ordinal(), domain)
	if err != nil {
		return Slice[T]{}, err
	}
	var t T
	elemSize := unsafe.Sizeof(t)
	if elemSize == 0 {
		elemSize = 1
	}
	if uint64(length) > math.MaxUint64/uint64(elemSize) {
		return Slice[T]{}, fmt.Errorf("cudamem: allocation size overflows for %d elements", length)
	}
	want := uint64(length) * uint64(elemSize)

	var ptr driver.DevicePtr
	var size uint64
	err = dev.WithContext(func() error {
		g, err := driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityMinimum)
		if err != nil {
			return fmt.Errorf("granularity: %w", err)
		}
		if size, err = roundUp(want, uint64(g)); err != nil {
			return err
		}
		allocations.Add(1)
		ptr, err = mapLocalized(dev.Ordinal(), &prop, size)
		return err
	})
	if err != nil {
		return Slice[T]{}, fmt.Errorf("cudamem: localized alloc in domain %d: %w", domain, err)
	}
	release := func(p driver.DevicePtr) error {
		return errors.Join(p.MemUnmap(uint(size)), p.MemAddressFree(uint(size)))
	}
	return Slice[T]{ptr: ptr, len: length, cap: length, elemSize: elemSize,
		alloc: &allocation{ptr: ptr, bytes: size, device: dev, release: release}}, nil
}

// mapLocalized creates size bytes with prop, reserves an address range
// for them, maps them there read-write for device ordinal and returns the
// address. The physical handle is released once mapped: the mapping holds
// it until it is unmapped. It undoes what it did if a step fails.
func mapLocalized(ordinal int, prop *driver.MemAllocationProp, size uint64) (driver.DevicePtr, error) {
	handle, err := driver.MemCreate(uint(size), prop, 0)
	if err != nil {
		return 0, fmt.Errorf("create %d bytes: %w", size, err)
	}
	defer driver.MemRelease(handle)
	ptr, err := driver.DevicePtr(0).MemAddressReserve(uint(size), 0, 0)
	if err != nil {
		return 0, fmt.Errorf("reserve %d bytes: %w", size, err)
	}
	if err := ptr.MemMap(uint(size), 0, handle, 0); err != nil {
		ptr.MemAddressFree(uint(size))
		return 0, fmt.Errorf("map %d bytes: %w", size, err)
	}
	access := driver.MemAccessDesc{
		Location: driver.MemLocation{Type: driver.MemLocationTypeDevice, Id: int32(ordinal)},
		Flags:    driver.MemAccessFlagsProtReadwrite,
	}
	if err := ptr.MemSetAccess(uint(size), &access, 1); err != nil {
		ptr.MemUnmap(uint(size))
		ptr.MemAddressFree(uint(size))
		return 0, fmt.Errorf("set access: %w", err)
	}
	return ptr, nil
}

// LocalityDomain returns the locality domain of the allocation holding
// ptr, as PointerAttributeLocalityDomainOrdinal reports it, or
// [NotLocalized]. A driver without the attribute returns an error.
func LocalityDomain(ptr driver.DevicePtr) (int, error) {
	var d int32
	if err := ptr.PointerGetAttribute(unsafe.Pointer(&d), driver.PointerAttributeLocalityDomainOrdinal); err != nil {
		return 0, fmt.Errorf("cudamem: locality domain of %#x: %w", uintptr(ptr), err)
	}
	return int(d), nil
}

// LocalityDomain returns the locality domain of the memory s refers to, or
// [NotLocalized]. See [LocalityDomain].
func (s Slice[T]) LocalityDomain() (int, error) {
	if s.ptr == 0 {
		return 0, errors.New("cudamem: locality domain of an empty slice")
	}
	var d int
	err := s.withPointer(func(p driver.DevicePtr) error {
		var err error
		d, err = LocalityDomain(p)
		return err
	})
	return d, err
}

// NewLocalizedPool creates a stream-ordered memory pool whose allocations
// lie in locality domain domain of dev: cuMemPoolCreate with
// MemLocationTypeDeviceLocalityDomain. Allocate from it with
// [AllocFromPool] and release it with [Pool.Close]. On a device with one
// domain, domain 0 makes an ordinary device pool, whose
// [Pool.LocalityDomain] is [NotLocalized].
func NewLocalizedPool(dev *Device, domain int) (*Pool, error) {
	if dev == nil {
		return nil, errors.New("cudamem: nil device passed to NewLocalizedPool")
	}
	loc, err := localizedLocation(dev.Ordinal(), domain)
	if err != nil {
		return nil, err
	}
	props := driver.MemPoolProps{AllocType: driver.MemAllocationTypePinned, Location: loc}
	var raw driver.MemoryPool
	err = dev.WithContext(func() error {
		var err error
		raw, err = driver.NewMemoryPool(&props)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("cudamem: create pool in locality domain %d: %w", domain, err)
	}
	return &Pool{raw: raw, device: dev, owned: true}, nil
}

// LocalityDomain returns the locality domain the pool allocates in, as
// MempoolAttrLocalityDomainId reports it, or [NotLocalized].
func (p *Pool) LocalityDomain() (int, error) {
	var d int32
	if err := p.withRaw(func(raw driver.MemoryPool) error {
		return raw.Attribute(driver.MempoolAttrLocalityDomainId, unsafe.Pointer(&d))
	}); err != nil {
		return 0, fmt.Errorf("cudamem: pool locality domain: %w", err)
	}
	return int(d), nil
}

// Close destroys a pool [NewLocalizedPool] created. Allocations still
// outstanding are freed by the driver once their streams complete. Close
// of a device's default pool does nothing.
func (p *Pool) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.owned || p.closed || p.raw == 0 {
		p.closed = true
		return nil
	}
	if p.device == nil {
		return errors.New("cudamem: nil pool device")
	}
	raw := p.raw
	if err := p.device.WithContext(raw.Close); err != nil {
		return fmt.Errorf("cudamem: destroy pool: %w", err)
	}
	p.raw = 0
	p.closed = true
	return nil
}

// AllocFromPool allocates length elements of T from p, ordered within
// stream, with the size bucketing of [AllocAsync]. Free the slice with
// [Slice.FreeAsync] or [Slice.Free].
func AllocFromPool[T any](p *Pool, stream *Stream, length int) (Slice[T], error) {
	if p == nil {
		return Slice[T]{}, errors.New("cudamem: nil pool passed to AllocFromPool")
	}
	if stream == nil {
		return Slice[T]{}, errors.New("cudamem: nil stream passed to AllocFromPool")
	}
	dev := stream.Device()
	return allocateAsyncSlice[T](dev, length, func(fn func(driver.Stream) error) error {
		return stream.WithHandle(func(handle driver.Stream) error {
			return dev.WithContext(func() error { return fn(handle) })
		})
	}, func(s driver.Stream, n uint) (driver.DevicePtr, error) {
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.closed || p.raw == 0 {
			return 0, errors.New("cudamem: pool is closed")
		}
		return p.raw.MemAllocFromPoolAsyncBytes(n, s)
	})
}
