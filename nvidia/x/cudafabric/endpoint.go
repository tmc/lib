package cudafabric

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// Endpoint owns one reserved logical endpoint ID and its process reference.
// The zero value is closed. Methods serialize lifecycle calls, but callers must
// separately synchronize outstanding device operations before Close or Unbind.
type Endpoint struct {
	mu                sync.Mutex
	id                driver.LogicalEndpointId
	reserved, created bool
	destroy           func(driver.LogicalEndpointId) error
	release           func(driver.LogicalEndpointId, uint32) error
}

// NewEndpoint reserves an ID and creates a logical endpoint. For multicast,
// call Add for every participating device, then Ready before binding memory.
// On failed creation and failed cleanup, the returned endpoint is non-nil and
// must be closed again to release its reservation.
func NewEndpoint(prop driver.LogicalEndpointProp) (*Endpoint, error) {
	a, max, err := driver.LogicalEndpointGetLimits(&prop)
	if err != nil {
		return nil, fmt.Errorf("cudafabric: endpoint limits: %w", err)
	}
	if a == 0 || prop.Size == 0 || prop.Size%a != 0 || prop.Size > max {
		return nil, fmt.Errorf("cudafabric: size %d outside endpoint limits alignment=%d maximum=%d", prop.Size, a, max)
	}
	return newEndpoint(func(id driver.LogicalEndpointId) error { return driver.LogicalEndpointCreate(id, &prop) })
}
func newEndpoint(create func(driver.LogicalEndpointId) error) (*Endpoint, error) {
	return newEndpointWith(create, driver.LogicalEndpointIdReserve, driver.LogicalEndpointIdRelease, driver.LogicalEndpointDestroy)
}
func newEndpointWith(create func(driver.LogicalEndpointId) error, reserve func(uint32) (driver.LogicalEndpointId, error), release func(driver.LogicalEndpointId, uint32) error, destroy func(driver.LogicalEndpointId) error) (*Endpoint, error) {
	id, err := reserve(1)
	if err != nil {
		return nil, fmt.Errorf("cudafabric: reserve endpoint: %w", err)
	}
	e := &Endpoint{id: id, reserved: true, release: release, destroy: destroy}
	if err = create(id); err != nil {
		cleanup := e.Close()
		if cleanup != nil {
			return e, errors.Join(fmt.Errorf("cudafabric: create/import endpoint: %w", err), cleanup)
		}
		return nil, fmt.Errorf("cudafabric: create/import endpoint: %w", err)
	}
	e.created = true
	return e, nil
}

// ImportEndpoint reserves an ID and imports a fabric IPC handle. The imported
// process reference is owned by the returned Endpoint.
func ImportEndpoint(h driver.LogicalEndpointFabricHandle) (*Endpoint, error) {
	return newEndpoint(func(id driver.LogicalEndpointId) error {
		err := driver.LogicalEndpointImport(id, uintptr(unsafe.Pointer(&h)), driver.LogicalEndpointIpcHandleTypeFabric)
		runtime.KeepAlive(&h)
		return err
	})
}

// ID returns the owned ID, or an error after Close.
func (e *Endpoint) ID() (driver.LogicalEndpointId, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.id, e.check()
}
func (e *Endpoint) check() error {
	if !e.created {
		return fmt.Errorf("cudafabric: endpoint is closed")
	}
	return nil
}

// Add adds dev to a multicast endpoint's team.
func (e *Endpoint) Add(dev driver.Device) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.check(); err != nil {
		return err
	}
	return wrapEndpoint("add device", e.id, dev.LogicalEndpointAdd(e.id))
}

// Ready reports construction readiness; false is not an error.
func (e *Endpoint) Ready() (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.check(); err != nil {
		return false, err
	}
	v, err := driver.LogicalEndpointQuery(e.id, 1)
	return v != 0, wrapEndpoint("query", e.id, err)
}
func (e *Endpoint) ready() error {
	v, err := driver.LogicalEndpointQuery(e.id, 1)
	if err != nil {
		return wrapEndpoint("query", e.id, err)
	}
	if v == 0 {
		return fmt.Errorf("cudafabric: endpoint %d is not ready", e.id)
	}
	return nil
}

// BindAddr binds existing device memory. The caller retains memory ownership.
func (e *Endpoint) BindAddr(dev driver.Device, offset uint64, ptr driver.DevicePtr, size uint64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.check(); err != nil {
		return err
	}
	if err := e.ready(); err != nil {
		return err
	}
	return wrapEndpoint("bind address", e.id, dev.LogicalEndpointBindAddr(e.id, offset, uintptr(ptr), size, 0))
}

// BindMem binds a CUDA allocation handle without taking ownership of it.
func (e *Endpoint) BindMem(dev driver.Device, offset, handle, memOffset, size uint64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.check(); err != nil {
		return err
	}
	if err := e.ready(); err != nil {
		return err
	}
	return wrapEndpoint("bind memory", e.id, dev.LogicalEndpointBindMem(e.id, offset, handle, memOffset, size, 0))
}

// Unbind removes a binding after the caller has waited for its users.
func (e *Endpoint) Unbind(dev driver.Device, offset, size uint64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.check(); err != nil {
		return err
	}
	return wrapEndpoint("unbind", e.id, dev.LogicalEndpointUnbind(e.id, offset, size))
}

// Export returns a shareable fabric handle. The endpoint must permit fabric IPC.
func (e *Endpoint) Export() (driver.LogicalEndpointFabricHandle, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	var h driver.LogicalEndpointFabricHandle
	if err := e.check(); err != nil {
		return h, err
	}
	err := driver.LogicalEndpointExport(uintptr(unsafe.Pointer(&h)), e.id, driver.LogicalEndpointIpcHandleTypeFabric)
	runtime.KeepAlive(&h)
	return h, wrapEndpoint("export", e.id, err)
}

// Close destroys this process reference, then releases its ID. A failed step
// retains ownership for retry. Close is idempotent after successful cleanup.
func (e *Endpoint) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.created {
		if err := e.destroy(e.id); err != nil {
			return wrapEndpoint("destroy", e.id, err)
		}
		e.created = false
	}
	if e.reserved {
		if err := e.release(e.id, 1); err != nil {
			return wrapEndpoint("release", e.id, err)
		}
		e.reserved = false
	}
	return nil
}
func wrapEndpoint(action string, id driver.LogicalEndpointId, err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("cudafabric: %s endpoint %d: %w", action, id, err)
}
