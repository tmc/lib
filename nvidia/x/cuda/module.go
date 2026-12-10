package cuda

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// Module owns a driver module and a retained primary context. Its zero value
// is closed. A Module must not be copied after first use.
type Module struct {
	mu  sync.RWMutex
	raw driver.Module
	ctx *Context
}

// OwnModule takes ownership of raw on success. raw must have been loaded in
// dev's primary context and must not subsequently be unloaded by the caller.
// On failure, ownership remains with the caller. The retained context lets the
// module outlive dev; Close releases that reference after unloading the module.
func OwnModule(dev *Device, raw driver.Module) (*Module, error) {
	if dev == nil || raw == 0 {
		return nil, fmt.Errorf("cuda: nil device or module")
	}
	if _, ok := dev.acquire(); !ok {
		return nil, fmt.Errorf("cuda: closed device")
	}
	defer dev.release()
	ctx, err := dev.raw.PrimaryCtxRetain()
	if err != nil {
		return nil, fmt.Errorf("cuda: retain module context: %w", err)
	}
	return &Module{raw: raw, ctx: &Context{raw: ctx, device: dev, isPrimary: true}}, nil
}

// Close waits for work in the module's context, unloads the module, and releases
// its context reference. It is safe to repeat and concurrent with Function and
// Kernel.Launch. Failed cleanup retains the remaining resources for retry.
func (m *Module) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.close(m.ctx.Run, driver.CtxSynchronize, m.raw.Close, m.ctx.Close)
}

// close releases resources in order. The caller holds m.mu.
func (m *Module) close(run func(func() error) error, synchronize, unload, release func() error) error {
	var err error
	if m.raw != 0 {
		err = run(func() error {
			if err := synchronize(); err != nil {
				return err
			}
			if err := unload(); err != nil {
				return err
			}
			m.raw = 0
			return nil
		})
		if m.raw != 0 {
			return fmt.Errorf("cuda: close module: %w", err)
		}
	}
	if m.ctx != nil {
		releaseErr := release()
		if releaseErr == nil {
			m.ctx = nil
		}
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return fmt.Errorf("cuda: close module: %w", err)
	}
	return nil
}

// Kernel is a function whose module lifetime is checked on every launch.
// Its zero value cannot be launched.
type Kernel struct {
	module *Module
	raw    driver.Function

	smemMu           sync.Mutex
	staticSmemCached bool
	staticSmem       int
	maxDynamicCached bool
	maxDynamicSmem   int
}

// Device returns the device whose context owns the kernel.
func (k *Kernel) Device() *Device {
	if k == nil || k.module == nil {
		return nil
	}
	m := k.module
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.ctx == nil {
		return nil
	}
	return m.ctx.device
}

// PotentialBlockSize suggests a block size with reasonable occupancy for a
// constant dynamic shared-memory allocation. It holds the module open while
// querying the driver.
func (k *Kernel) PotentialBlockSize(dynamicSMemBytes uint, blockSizeLimit int) (minGridSize, blockSize int, err error) {
	if blockSizeLimit < 0 || blockSizeLimit > math.MaxInt32 {
		return 0, 0, fmt.Errorf("cuda: invalid block size limit %d", blockSizeLimit)
	}
	err = k.run(func() error {
		grid, block, err := k.raw.MaxPotentialBlockSize(0, dynamicSMemBytes, int32(blockSizeLimit))
		minGridSize, blockSize = int(grid), int(block)
		return err
	})
	if err != nil {
		return 0, 0, fmt.Errorf("cuda: potential block size: %w", err)
	}
	return minGridSize, blockSize, nil
}

// Function resolves a kernel and retains its module owner. Names must be
// nonempty and contain no NUL byte. Closing the module invalidates its kernels.
func (m *Module) Function(name string) (*Kernel, error) {
	if m == nil {
		return nil, fmt.Errorf("cuda: closed module")
	}
	if name == "" || strings.ContainsRune(name, 0) {
		return nil, fmt.Errorf("cuda: invalid kernel name")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw == 0 {
		return nil, fmt.Errorf("cuda: closed module")
	}
	var fn driver.Function
	err := m.ctx.Run(func() error {
		var err error
		fn, err = m.raw.Function(name)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("cuda: find kernel %q: %w", name, err)
	}
	return &Kernel{module: m, raw: fn}, nil
}

// WithGlobal calls fn with a device global's address and byte size, in the
// module's context and while excluding Close. The address must not escape the
// call. The callback must not call methods on m.
func (m *Module) WithGlobal(name string, fn func(driver.DevicePtr, uint) error) error {
	if m == nil {
		return fmt.Errorf("cuda: closed module")
	}
	if name == "" || strings.ContainsRune(name, 0) {
		return fmt.Errorf("cuda: invalid global name")
	}
	if fn == nil {
		return fmt.Errorf("cuda: nil global function")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw == 0 {
		return fmt.Errorf("cuda: closed module")
	}
	return m.ctx.Run(func() error {
		ptr, size, err := m.raw.Global(name)
		if err != nil {
			return fmt.Errorf("cuda: find global %q: %w", name, err)
		}
		return fn(ptr, size)
	})
}

// Attribute queries an integer attribute of the kernel, such as its static
// shared-memory size or register count.
func (k *Kernel) Attribute(attrib driver.FunctionAttribute) (int, error) {
	var val int32
	err := k.run(func() error {
		var err error
		val, err = k.raw.Attribute(attrib)
		return err
	})
	if err != nil {
		return 0, fmt.Errorf("cuda: kernel get attribute %v: %w", attrib, err)
	}
	return int(val), nil
}

// SetAttribute sets an integer attribute of the kernel. The driver accepts
// only a few attributes here; raising
// [driver.FuncAttributeMaxDynamicSharedSizeBytes] above the default is the
// common use, and the device caps it at
// [driver.DevAttrMaxSharedMemoryPerBlockOptin] less the static allocation.
func (k *Kernel) SetAttribute(attrib driver.FunctionAttribute, value int) error {
	if value < 0 || value > math.MaxInt32 {
		return fmt.Errorf("cuda: kernel set attribute %v: value %d out of range", attrib, value)
	}
	if err := k.run(func() error { return k.raw.SetAttribute(attrib, int32(value)) }); err != nil {
		return fmt.Errorf("cuda: kernel set attribute %v: %w", attrib, err)
	}
	if attrib == driver.FuncAttributeMaxDynamicSharedSizeBytes {
		k.smemMu.Lock()
		k.maxDynamicCached = false
		k.smemMu.Unlock()
	}
	return nil
}

// run executes fn in the module's context while holding the module open.
func (k *Kernel) run(fn func() error) error {
	if k == nil || k.module == nil {
		return fmt.Errorf("cuda: closed module")
	}
	m := k.module
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == 0 {
		return fmt.Errorf("cuda: closed module")
	}
	return m.ctx.run(fn, false)
}

// Launch submits a kernel with grid and block dimensions in x, y, z order.
// stream and device arguments must belong to the module's context. Argument
// values are copied during the call; device allocations must remain live until
// execution finishes. Closing the module waits for that execution.
func (k *Kernel) LaunchRaw(grid, block [3]uint32, sharedBytes uint32, stream driver.Stream, args []unsafe.Pointer) error {
	if k == nil || k.module == nil {
		return fmt.Errorf("cuda: closed module")
	}
	m := k.module
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == 0 {
		return fmt.Errorf("cuda: closed module")
	}
	for i := range grid {
		if grid[i] == 0 || block[i] == 0 {
			return fmt.Errorf("cuda: zero launch dimension")
		}
	}
	if err := m.ctx.run(func() error {
		return k.raw.LaunchKernel(driver.Dim3{X: grid[0], Y: grid[1], Z: grid[2]}, driver.Dim3{X: block[0], Y: block[1], Z: block[2]}, sharedBytes, stream, args)
	}, false); err != nil {
		return fmt.Errorf("cuda: launch kernel: %w", err)
	}
	return nil
}

// Raw returns the underlying driver.Function handle.
func (k *Kernel) Raw() driver.Function {
	if k == nil {
		return 0
	}
	return k.raw
}

// LaunchEx submits a kernel with extended launch configuration (such as launch attributes).
func (k *Kernel) LaunchEx(config *driver.LaunchConfig, args []unsafe.Pointer) error {
	if k == nil || k.module == nil {
		return fmt.Errorf("cuda: closed module")
	}
	m := k.module
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == 0 {
		return fmt.Errorf("cuda: closed module")
	}
	if config == nil {
		return fmt.Errorf("cuda: nil launch config")
	}
	if config.GridDim.X == 0 || config.GridDim.Y == 0 || config.GridDim.Z == 0 ||
		config.BlockDim.X == 0 || config.BlockDim.Y == 0 || config.BlockDim.Z == 0 {
		return fmt.Errorf("cuda: zero launch dimension")
	}
	if err := m.ctx.run(func() error {
		return k.raw.LaunchKernelEx(config, args)
	}, false); err != nil {
		return fmt.Errorf("cuda: launch kernel ex: %w", err)
	}
	return nil
}

// Grid begins a fluent launch configuration for k with 3D grid dimensions.
func (k *Kernel) Grid(x, y, z uint32) *Launcher {
	return OwnedKernel(k).Grid(x, y, z)
}

// Block begins a fluent launch configuration for k with 3D thread-block dimensions.
func (k *Kernel) Block(x, y, z uint32) *Launcher {
	return OwnedKernel(k).Block(x, y, z)
}

// SharedMem begins a fluent launch configuration for k with dynamic shared memory bytes.
func (k *Kernel) SharedMem(bytes uint32) *Launcher {
	return OwnedKernel(k).SharedMem(bytes)
}

// On begins a fluent launch configuration for k bound to stream.
func (k *Kernel) On(stream *Stream) *Launcher {
	return OwnedKernel(k).On(stream)
}

// Config begins a fluent launch configuration for k from cfg.
func (k *Kernel) Config(cfg Config) *Launcher {
	return OwnedKernel(k).Config(cfg)
}

// WithAttrs begins a fluent launch configuration for k with extended launch attributes.
func (k *Kernel) WithAttrs(attrs ...driver.LaunchAttribute) *Launcher {
	return OwnedKernel(k).WithAttrs(attrs...)
}

// WithCooperative begins a fluent cooperative launch configuration for k.
func (k *Kernel) WithCooperative(enable bool) *Launcher {
	return OwnedKernel(k).WithCooperative(enable)
}

// WithClusterDim begins a fluent launch configuration for k with thread-block cluster dimensions.
func (k *Kernel) WithClusterDim(dim driver.Dim3) *Launcher {
	return OwnedKernel(k).WithClusterDim(dim)
}

// WithProgrammaticStreamSerialization begins a fluent PDL launch configuration for k.
func (k *Kernel) WithProgrammaticStreamSerialization(enable bool) *Launcher {
	return OwnedKernel(k).WithProgrammaticStreamSerialization(enable)
}

// WithDeviceUpdatable begins a fluent device-updatable graph node configuration for k.
func (k *Kernel) WithDeviceUpdatable(enable bool) *Launcher {
	return OwnedKernel(k).WithDeviceUpdatable(enable)
}

// WithSignature begins a fluent launch configuration for k validated against sig.
func (k *Kernel) WithSignature(sig Signature) *Launcher {
	return OwnedKernel(k).WithSignature(sig)
}

// WithCheck begins a fluent launch configuration for k with a pre-launch check hook.
func (k *Kernel) WithCheck(fn func(args []any) error) *Launcher {
	return OwnedKernel(k).WithCheck(fn)
}

// Count begins a fluent launch configuration for k recording submissions into c.
func (k *Kernel) Count(c *Counter) *Launcher {
	return OwnedKernel(k).Count(c)
}

// Launch dispatches k with a default 1x1x1 grid and 1x1x1 block, marshaling Go
// values and typed Slice[T] arguments while holding the parent module open.
// args are kernel arguments only: Launch refuses LaunchRaw's positional
// grid, block, shared bytes and stream. Configure those with Grid, Block,
// SharedMem and On, or call LaunchRaw.
func (k *Kernel) Launch(args ...any) error {
	if err := checkKernelArgs(args); err != nil {
		return err
	}
	return OwnedKernel(k).Launch(args...)
}

// checkKernelArgs reports launch configuration passed to Launch as kernel
// arguments: a grid and block in front, as LaunchRaw takes them, or a
// stream anywhere. Kernel.Launch took LaunchRaw's arguments before it took
// kernel arguments, and that call still compiles. A Dim3 and a *Stream pack
// without error, so without this check it launches with the shape as the
// kernel's parameters.
func checkKernelArgs(args []any) error {
	if len(args) >= 2 && isLaunchDims(args[0]) && isLaunchDims(args[1]) {
		return fmt.Errorf("cuda: launch: arguments 0 and 1 are a grid and block (%T, %T); Launch takes kernel arguments only: use Grid and Block, or LaunchRaw", args[0], args[1])
	}
	for i, a := range args {
		switch a.(type) {
		case *Stream, driver.Stream:
			return fmt.Errorf("cuda: launch: argument %d is a stream (%T); Launch takes kernel arguments only: use On, or LaunchRaw", i, a)
		}
	}
	return nil
}

func isLaunchDims(a any) bool {
	switch a.(type) {
	case [3]uint32, *[3]uint32, driver.Dim3, *driver.Dim3:
		return true
	}
	return false
}
