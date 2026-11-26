package hotswap

import (
	"context"
	"crypto/sha256"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// Source describes one kernel source and its entry point. Flags are NVRTC
// flags. The caller must not change Flags during compilation.
type Source struct {
	Code     string
	Filename string
	Entry    string
	Flags    []string
	// Contract holds declared clauses, such as Overlap and Identity, that
	// are merged with those derived from the compiled PTX.
	Contract Contract
}

// Compilation records the compiler's PTX, cache key and header dependencies.
// Treat a Compilation as immutable after Compile returns. It owns no loaded
// CUDA module. Native loader identity is retained privately.
type Compilation struct {
	PTX          string
	Key          string
	Entry        string
	Dependencies []kernel.Dependency
	native       *nvrtc.CompiledModule
	entry        string
	image        []byte
	ptxOnly      bool
	loader       *NVRTCLoader
}

// Loader compiles without a GPU lease and loads under the service's per-request
// lease. A nonnil Kernel returned with an error is still owned by the caller.
// Cleanup errors may additionally implement io.Closer and require retry before
// the device closes. Implementations must retain those owners on failure.
// Owners need not be comparable. If two same-typed owner values cannot be
// compared, the service retains both and returns CleanupIdentityError so the
// caller can explicitly resolve aliases before cleanup continues.
type Loader interface {
	Compile(context.Context, Source) (*Compilation, error)
	Load(context.Context, *Compilation) (Kernel, error)
}

// Kernel is one loaded function and its module owner. Launch submits work;
// Wait confirms completion of the supplied stream, or the whole owning context
// for a nil stream. A canceled or failed Wait does not establish completion.
// Close must retain unresolved resources on error and permit retry.
type Kernel interface {
	Raw() driver.Function
	Launch(cuda.Config, ...any) error
	Wait(context.Context, *cuda.Stream) error
	Close() error
}

// NVRTCLoader compiles with nvrtcx's toolchain-aware cache and loads owned CUDA
// modules. The device must remain open until the service and all pending
// cleanup owners have closed. Its zero value is not usable.
type NVRTCLoader struct {
	dev      *cuda.Device
	includes []string
}

// NewNVRTCLoader uses disk include directories, so header edits can participate
// in compilation and Dependencies. It copies includes and does not take a GPU
// lease or create a CUDA device.
func NewNVRTCLoader(dev *cuda.Device, includes ...string) (*NVRTCLoader, error) {
	if dev == nil {
		return nil, fmt.Errorf("create loader: nil device")
	}
	return &NVRTCLoader{dev: dev, includes: append([]string(nil), includes...)}, nil
}

// Compile produces native CUBIN while retaining PTX for the service ABI check.
// Compiler context cancellation is independent of a GPU request lease.
func (l *NVRTCLoader) Compile(ctx context.Context, source Source) (*Compilation, error) {
	if l == nil || l.dev == nil {
		return nil, fmt.Errorf("compile kernel: nil loader device")
	}
	if ctx == nil {
		return nil, fmt.Errorf("compile kernel: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if source.Code == "" || source.Filename == "" || source.Entry == "" {
		return nil, fmt.Errorf("compile kernel: source, filename and entry are required")
	}
	opts := []nvrtc.Option{nvrtc.WithName(source.Filename), nvrtc.WithDeviceArch(l.dev)}
	if len(l.includes) != 0 {
		opts = append(opts, nvrtc.WithIncludePaths(l.includes...))
	}
	for _, flag := range source.Flags {
		opts = append(opts, nvrtc.WithFlag(flag))
	}
	cm, err := nvrtc.CompileContext(ctx, source.Code, opts...)
	if err != nil {
		return nil, fmt.Errorf("compile kernel: %w", err)
	}
	if _, err := cuda.SignatureFromPTX(cm.PTX(), source.Entry); err != nil {
		return nil, fmt.Errorf("compile kernel entry: %w", err)
	}
	return &Compilation{PTX: cm.PTX(), Key: cm.Key(), Entry: source.Entry, Dependencies: cm.Dependencies(), native: cm, entry: source.Entry, loader: l}, nil
}

// Load loads this loader's native compilation and binds its declared entry.
// A partial module owner remains reachable through the result or cleanup error.
func (l *NVRTCLoader) Load(ctx context.Context, c *Compilation) (Kernel, error) {
	if l == nil || l.dev == nil {
		return nil, fmt.Errorf("load kernel: nil loader device")
	}
	if ctx == nil {
		return nil, fmt.Errorf("load kernel: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := l.validateCompilation(c); err != nil {
		return nil, fmt.Errorf("load kernel: %w", err)
	}
	if _, err := checkNativeEntries(c, []string{c.Entry}); err != nil {
		return nil, fmt.Errorf("load kernel: %w", err)
	}
	sig, err := cuda.SignatureFromPTX(c.PTX, c.Entry)
	if err != nil {
		return nil, fmt.Errorf("load kernel signature: %w", err)
	}
	module, _, err := c.native.LoadOwnedOutput(l.dev, nvrtc.OutputCUBIN)
	if module == nil {
		return nil, err
	}
	result := &nativeKernel{module: module, dev: l.dev, signature: sig, entry: c.Entry, cubinSHA256: fmt.Sprintf("%x", sha256.Sum256(c.native.CUBIN()))}
	if err != nil {
		return result, err
	}
	result.function, err = module.Function(c.Entry)
	if err != nil {
		return result, fmt.Errorf("bind kernel: %w", err)
	}
	return result, nil
}

type nativeKernel struct {
	cubinSHA256 string
	entry       string
	module      *cuda.Module
	function    *cuda.Kernel
	dev         *cuda.Device
	signature   cuda.Signature
}

func (k *nativeKernel) Raw() driver.Function {
	if k == nil || k.function == nil {
		return 0
	}
	return k.function.Raw()
}

func (k *nativeKernel) Launch(cfg cuda.Config, args ...any) error {
	if k == nil || k.function == nil {
		return fmt.Errorf("launch kernel: missing function")
	}
	return cuda.OwnedKernel(k.function).Config(cfg).WithSignature(k.signature).Launch(args...)
}

func (k *nativeKernel) Wait(ctx context.Context, stream *cuda.Stream) error {
	if k == nil || k.module == nil || k.dev == nil {
		return fmt.Errorf("wait for kernel: missing module")
	}
	if ctx == nil {
		return fmt.Errorf("wait for kernel: nil context")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if stream != nil {
		if stream.Device() != k.dev {
			return fmt.Errorf("wait for kernel: stream belongs to another device owner")
		}
		return stream.Synchronize(ctx)
	}
	// Default-stream completion requires a context synchronization. Once the
	// driver call begins it is synchronous; a native process watchdog bounds it.
	return k.dev.WithContext(driver.CtxSynchronize)
}

func (k *nativeKernel) Close() error {
	if k == nil || k.module == nil {
		return nil
	}
	return k.module.Close()
}
