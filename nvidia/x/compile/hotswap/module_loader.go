package hotswap

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// LoadModule loads this loader's native compilation once and binds every
// entry. A partial module owner remains reachable through the result.
func (l *NVRTCLoader) LoadModule(ctx context.Context, c *Compilation, entries []string) (ModuleImage, error) {
	if l == nil || l.dev == nil {
		return nil, fmt.Errorf("load module: nil loader device")
	}
	if ctx == nil {
		return nil, fmt.Errorf("load module: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := l.validateCompilation(c); err != nil {
		return nil, fmt.Errorf("load module: %w", err)
	}
	if _, err := checkNativeEntries(c, entries); err != nil {
		return nil, fmt.Errorf("load module: %w", err)
	}
	signatures := make([]cuda.Signature, len(entries))
	for i, entry := range entries {
		sig, err := cuda.SignatureFromPTX(c.PTX, entry)
		if err != nil {
			return nil, fmt.Errorf("load module signature: %w", err)
		}
		signatures[i] = sig
	}
	module, _, err := c.native.LoadOwnedOutput(l.dev, nvrtc.OutputCUBIN)
	if module == nil {
		return nil, err
	}
	image := &nativeImage{module: module, dev: l.dev, signatures: signatures, functions: make([]*cuda.Kernel, len(entries))}
	if err != nil {
		return image, err
	}
	for i, entry := range entries {
		image.functions[i], err = module.Function(entry)
		if err != nil {
			return image, fmt.Errorf("bind module entry: %w", err)
		}
	}
	return image, nil
}

type nativeImage struct {
	module     *cuda.Module
	dev        *cuda.Device
	functions  []*cuda.Kernel
	signatures []cuda.Signature
}

func (m *nativeImage) Raw(entry int) driver.Function {
	if m == nil || entry < 0 || entry >= len(m.functions) || m.functions[entry] == nil {
		return 0
	}
	return m.functions[entry].Raw()
}

func (m *nativeImage) Launch(entry int, cfg cuda.Config, args ...any) error {
	if m.Raw(entry) == 0 {
		return fmt.Errorf("launch module entry: missing function")
	}
	return cuda.OwnedKernel(m.functions[entry]).Config(cfg).WithSignature(m.signatures[entry]).Launch(args...)
}

func (m *nativeImage) Wait(ctx context.Context, stream *cuda.Stream) error {
	if m == nil || m.module == nil {
		return fmt.Errorf("wait for module: missing module")
	}
	return (&nativeKernel{module: m.module, dev: m.dev}).Wait(ctx, stream)
}

func (m *nativeImage) Close() error {
	if m == nil || m.module == nil {
		return nil
	}
	return m.module.Close()
}

func (m *nativeImage) replayDevice() *cuda.Device {
	if m == nil {
		return nil
	}
	return m.dev
}
