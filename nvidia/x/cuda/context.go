package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

// Context wraps a CUDA execution context.
type Context struct {
	raw       driver.Context
	device    *Device
	isPrimary bool

	// mu guards released, users and drained. A Run does not hold mu while
	// fn runs, so one Run can nest another while Release waits.
	mu       sync.Mutex
	released bool
	users    int
	drained  chan struct{} // closed when users drops to zero, if Release waits
}

// Raw returns the underlying driver.Context handle.
func (c *Context) Raw() driver.Context {
	return c.raw
}

// Device returns the device associated with this context.
func (c *Context) Device() *Device {
	return c.device
}

// Run executes the given function with this context bound as the current context
// for the calling OS thread. It guarantees that the goroutine will not be migrated
// to another OS thread during execution via runtime.LockOSThread. Run restores the
// context that was current on that thread before it returns, including when fn
// changes the binding, returns an error, or panics. Operations inside Run may
// reuse its binding. Run does not leave a new binding on the calling thread.
func (c *Context) Run(fn func() error) (err error) {
	return c.run(fn, true)
}

// run may omit restoration when the context was already current, but only if
// restore is false and fn is an internal operation that cannot change it.
func (c *Context) run(fn func() error, restore bool) (err error) {
	if c == nil {
		return errors.New("cuda: nil context")
	}
	if !c.acquire() {
		return errors.New("cuda: context is released")
	}
	defer c.release()

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	previous, err := driver.CtxGetCurrent()
	if err != nil {
		return fmt.Errorf("cuda: get current context: %w", err)
	}
	if previous != c.raw {
		if err := c.raw.SetCurrent(); err != nil {
			return fmt.Errorf("cuda: set current context: %w", err)
		}
	}
	// Public callbacks may rebind even when our context was already current.
	if restore || previous != c.raw {
		defer func() {
			if restoreErr := previous.SetCurrent(); restoreErr != nil {
				err = errors.Join(err, fmt.Errorf("cuda: restore current context: %w", restoreErr))
			}
		}()
	}
	return fn()
}

// Synchronize blocks the host until all preceding commands in the context have finished.
func (c *Context) Synchronize() error {
	return c.Run(func() error {
		if err := driver.CtxSynchronize(); err != nil {
			return fmt.Errorf("cuda: context synchronize: %w", err)
		}
		return nil
	})
}

// acquire begins a use of c, or reports false if c is released. Each
// successful acquire must be paired with release. Uses do not exclude one
// another, and a pending Release does not hold off a new one; Release waits
// for every use to end. See Device.acquire for why this is not an RWMutex.
func (c *Context) acquire() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.released {
		return false
	}
	c.users++
	return true
}

// release ends a use begun by acquire.
func (c *Context) release() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.users--
	if c.users == 0 && c.drained != nil {
		close(c.drained)
		c.drained = nil
	}
}

// Close releases the context. If this context was obtained via [Device.PrimaryContext],
// it releases the reference. Otherwise, it destroys the context. Close
// waits for calls to Run in progress to end. Repeated calls are safe.
func (c *Context) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for c.users > 0 {
		if c.drained == nil {
			c.drained = make(chan struct{})
		}
		drained := c.drained
		c.mu.Unlock()
		<-drained
		c.mu.Lock()
	}
	if c.released {
		return nil
	}
	if !c.isPrimary && c.raw == 0 {
		c.released = true
		return nil
	}
	if c.isPrimary && c.device != nil {
		if err := c.device.raw.PrimaryCtxRelease(); err != nil {
			return fmt.Errorf("cuda: release primary context: %w", err)
		}
		c.released = true
		return nil
	}
	if err := c.raw.Close(); err != nil {
		return fmt.Errorf("cuda: destroy context: %w", err)
	}
	c.released = true
	return nil
}
