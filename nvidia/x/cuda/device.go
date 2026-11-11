package cuda

import (
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

// Device represents a CUDA-capable GPU device.
type Device struct {
	ordinal int
	raw     driver.Device

	// mu guards ctx, users and drained. A use of ctx (see acquire) does
	// not hold mu, so one use can nest another while Close waits.
	mu      sync.Mutex
	ctx     *Context
	users   int
	drained chan struct{} // closed when users drops to zero, if Close waits

	defaultOnce   sync.Once
	defaultStream *Stream
}

// NewDevice returns a handle to the CUDA device with the specified ordinal.
func NewDevice(ordinal int) (*Device, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	dev, err := driver.DeviceGet(ordinal)
	if err != nil {
		return nil, fmt.Errorf("cuda: device %d: %w", ordinal, err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		return nil, fmt.Errorf("cuda: device %d retain primary context: %w", ordinal, err)
	}
	d := &Device{
		ordinal: ordinal,
		raw:     dev,
	}
	d.ctx = &Context{raw: ctx, device: d, isPrimary: true}
	return d, nil
}

// Ordinal returns the device ordinal index.
func (d *Device) Ordinal() int {
	return d.ordinal
}

// Raw returns the underlying driver.Device handle.
func (d *Device) Raw() driver.Device {
	return d.raw
}

// Name returns the human-readable identifier of the device.
func (d *Device) Name() (string, error) {
	name, err := d.raw.Name()
	if err != nil {
		return "", fmt.Errorf("cuda: device %d get name: %w", d.ordinal, err)
	}
	return name, nil
}

// TotalMem returns the total available device global memory in bytes.
func (d *Device) TotalMem() (uint64, error) {
	bytes, err := d.raw.TotalMem()
	if err != nil {
		return 0, fmt.Errorf("cuda: device %d total mem: %w", d.ordinal, err)
	}
	return uint64(bytes), nil
}

// ComputeCapability returns the major and minor compute capability revision numbers.
func (d *Device) ComputeCapability() (major, minor int, err error) {
	maj, err := d.raw.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return 0, 0, fmt.Errorf("cuda: device %d compute capability major: %w", d.ordinal, err)
	}
	min, err := d.raw.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return 0, 0, fmt.Errorf("cuda: device %d compute capability minor: %w", d.ordinal, err)
	}
	return int(maj), int(min), nil
}

// Attribute queries an integer hardware or driver attribute on the device.
func (d *Device) Attribute(attrib driver.DeviceAttribute) (int, error) {
	val, err := d.raw.Attribute(attrib)
	if err != nil {
		return 0, fmt.Errorf("cuda: device %d get attribute %v: %w", d.ordinal, attrib, err)
	}
	return int(val), nil
}

// MultiprocessorCount returns the number of physical Streaming Multiprocessors (SMs) on the device.
func (d *Device) MultiprocessorCount() (int, error) {
	return d.Attribute(driver.DevAttrMultiprocessorCount)
}

// PrimaryContext returns and retains the primary context associated with this device.
func (d *Device) PrimaryContext() (*Context, error) {
	ctx, err := d.raw.PrimaryCtxRetain()
	if err != nil {
		return nil, fmt.Errorf("cuda: device %d retain primary context: %w", d.ordinal, err)
	}
	return &Context{
		raw:       ctx,
		device:    d,
		isPrimary: true,
	}, nil
}

// WithContext executes the given closure with the device's primary context bound
// to the current OS thread, guaranteeing OS thread affinity for the duration of the call.
func (d *Device) WithContext(fn func() error) error {
	if d == nil {
		return fmt.Errorf("cuda: nil or closed device")
	}
	ctx, ok := d.acquire()
	if !ok {
		return fmt.Errorf("cuda: nil or closed device")
	}
	defer d.release()
	return ctx.Run(fn)
}

// acquire begins a use of d's primary context and returns it, or reports
// false if d is closed. Each successful acquire must be paired with release.
//
// Uses do not exclude one another, and a pending Close does not hold off a
// new one; Close waits for every use to end. With a reader-writer lock in
// its place, a use that nests another (fn calling WithContext) deadlocks
// once a Close is waiting: the nested read queues behind the writer, which
// waits for the outer read.
func (d *Device) acquire() (*Context, bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil, false
	}
	d.users++
	return d.ctx, true
}

// release ends a use begun by acquire.
func (d *Device) release() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.users--
	if d.users == 0 && d.drained != nil {
		close(d.drained)
		d.drained = nil
	}
}

// Close releases the primary-context reference retained by NewDevice, after
// waiting for uses of it in progress to end. A Device must not be used after
// Close returns.
func (d *Device) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	for d.users > 0 {
		if d.drained == nil {
			d.drained = make(chan struct{})
		}
		drained := d.drained
		d.mu.Unlock()
		<-drained
		d.mu.Lock()
	}
	if d.ctx == nil {
		return nil
	}
	err := d.ctx.Release()
	if err == nil {
		d.ctx = nil
	}
	return err
}

// DefaultStream returns the device's legacy default stream, the stream that carries
// work submitted without a stream of its own. The returned Stream is never nil and is
// shared by every caller, so code can always name a stream instead of branching on nil.
// [Stream.Close] on it drains registered cleanups without destroying the handle.
func (d *Device) DefaultStream() *Stream {
	d.defaultOnce.Do(func() {
		d.defaultStream = &Stream{device: d, isDefault: true}
	})
	return d.defaultStream
}

// NewStream creates a new asynchronous stream on the device with default flags.
// The caller must close any nonnil stream, including when an error is returned.
func (d *Device) NewStream() (*Stream, error) {
	return d.NewStreamWithFlags(0)
}

// NewStreamWithFlags creates a new asynchronous stream on the device with specified flags (e.g. driver.StreamNonBlocking).
// If creation succeeds but context restoration fails, it returns the stream and
// an error. The caller must close every nonnil stream.
func (d *Device) NewStreamWithFlags(flags driver.StreamFlags) (*Stream, error) {
	return d.newStreamWith(flags, d.WithContext, driver.NewStream)
}

// NewGreenStream creates a non-blocking stream in the green context g, a
// green context on this device. Kernels launched on the stream, and the
// kernel nodes of graphs captured on it, run only on g's SMs. A green
// context shares the device's primary context for memory and modules, so
// the stream can launch kernels loaded through d on memory allocated
// through d. The caller must close any nonnil stream before destroying g.
func (d *Device) NewGreenStream(g driver.GreenCtx) (*Stream, error) {
	if g == 0 {
		return nil, fmt.Errorf("cuda: create green stream: nil green context")
	}
	return d.newStreamWith(driver.StreamNonBlocking, d.WithContext, func(flags driver.StreamFlags) (driver.Stream, error) {
		return g.StreamCreate(flags, 0)
	})
}

func (d *Device) newStreamWith(flags driver.StreamFlags, run func(func() error) error, create func(driver.StreamFlags) (driver.Stream, error)) (*Stream, error) {
	var s *Stream
	err := run(func() error {
		raw, err := create(flags)
		if err != nil {
			return err
		}
		s = &Stream{
			raw:    raw,
			device: d,
		}
		return nil
	})
	if err != nil {
		return s, fmt.Errorf("cuda: create stream: %w", err)
	}
	return s, nil
}

// NewEvent creates a new CUDA event on the device with default flags.
// The caller must close any nonnil event, including when an error is returned.
func (d *Device) NewEvent() (*Event, error) {
	return d.NewEventWithFlags(0)
}

// NewEventWithFlags creates a new CUDA event on the device with specified flags (e.g. driver.EventDisableTiming, driver.EventBlockingSync).
// If creation succeeds but context restoration fails, it returns the event and
// an error. The caller must close every nonnil event.
func (d *Device) NewEventWithFlags(flags driver.EventFlags) (*Event, error) {
	return d.newEventWith(flags, d.WithContext, driver.NewEvent)
}

func (d *Device) newEventWith(flags driver.EventFlags, run func(func() error) error, create func(driver.EventFlags) (driver.Event, error)) (*Event, error) {
	var e *Event
	err := run(func() error {
		raw, err := create(flags)
		if err != nil {
			return err
		}
		e = &Event{
			raw:    raw,
			device: d,
		}
		return nil
	})
	if err != nil {
		return e, fmt.Errorf("cuda: create event: %w", err)
	}
	return e, nil
}
