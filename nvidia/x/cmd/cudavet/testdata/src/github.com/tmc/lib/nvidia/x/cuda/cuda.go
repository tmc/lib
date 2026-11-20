// Package cuda is a declaration-only stand-in for the real x/cuda package,
// whose Stream and Event wrap a driver handle and release it with Close.
package cuda

import (
	"context"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

type Device struct{}

func NewDevice(ordinal int) (*Device, error)        { return nil, nil }
func (d *Device) Raw() driver.Device                { return 0 }
func (d *Device) DefaultStream() *Stream            { return nil }
func (d *Device) NewStream() (*Stream, error)       { return nil, nil }
func (d *Device) NewEvent() (*Event, error)         { return nil, nil }
func (d *Device) WithContext(fn func() error) error { return nil }
func (d *Device) PrimaryContext() (*Context, error) { return nil, nil }
func (d *Device) Close() error                      { return nil }

type Stream struct{}

func (s *Stream) Raw() driver.Stream                    { return 0 }
func (s *Stream) Query() (bool, error)                  { return false, nil }
func (s *Stream) Synchronize(ctx context.Context) error { return nil }
func (s *Stream) WaitEvent(e *Event) error              { return nil }
func (s *Stream) Close() error                          { return nil }

type Event struct{}

func (e *Event) Raw() driver.Event                     { return 0 }
func (e *Event) Record(s *Stream) error                { return nil }
func (e *Event) Query() (bool, error)                  { return false, nil }
func (e *Event) Synchronize(ctx context.Context) error { return nil }
func (e *Event) Close() error                          { return nil }

type Context struct{}

func (c *Context) Synchronize() error              { return nil }
func (c *Context) Run(fn func() error) (err error) { return nil }
func (c *Context) Close() error                    { return nil }

type Slice[T any] struct {
	alloc *allocation
}

type allocation struct{}

func (s Slice[T]) Close() error                                    { return nil }
func (s Slice[T]) CopyFromHostAsync(src []T, stream *Stream) error { return nil }
func (s Slice[T]) CopyToHostAsync(dst []T, stream *Stream) error   { return nil }

func (s Slice[T]) Slice(low, high int) Slice[T] { return s }
func (s Slice[T]) Len() int                     { return 0 }

type Module struct{}

func (m *Module) Function(name string) (*Kernel, error) { return nil, nil }

type Kernel struct{}

func (k *Kernel) LaunchEx(config *driver.LaunchConfig, args []unsafe.Pointer) error { return nil }
func (k *Kernel) WithProgrammaticStreamSerialization(enable bool) *Launcher         { return nil }

type Launcher struct{}

func RawKernel(fn driver.Function) *Launcher                                  { return nil }
func OwnedKernel(fn *Kernel) *Launcher                                        { return nil }
func (l *Launcher) Grid(x, y, z uint32) *Launcher                             { return l }
func (l *Launcher) Block(x, y, z uint32) *Launcher                            { return l }
func (l *Launcher) SharedMem(bytes uint32) *Launcher                          { return l }
func (l *Launcher) On(s *Stream) *Launcher                                    { return l }
func (l *Launcher) WithAttrs(attrs ...driver.LaunchAttribute) *Launcher       { return l }
func (l *Launcher) WithProgrammaticStreamSerialization(enable bool) *Launcher { return l }
func (l *Launcher) Launch(args ...any) error                                  { return nil }

func ProgrammaticStreamSerializationAttr(enable bool) driver.LaunchAttribute {
	return driver.LaunchAttribute{}
}
