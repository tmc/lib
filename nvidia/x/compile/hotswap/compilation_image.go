package hotswap

import (
	"bytes"
	"fmt"
)

// NewCompilationWithCUBIN returns a compilation for a custom Loader. The
// loader must use the same image for Load and provide its matching PTX and
// entry. The compilation copies the image.
func NewCompilationWithCUBIN(ptx, key, entry string, image []byte) *Compilation {
	return &Compilation{PTX: ptx, Key: key, Entry: entry, entry: entry, image: bytes.Clone(image)}
}

// NewPTXCompilation returns a compilation for a Loader whose Load method
// consumes PTX directly. The loader must load the PTX in the compilation.
func NewPTXCompilation(ptx, key, entry string) *Compilation {
	return &Compilation{PTX: ptx, Key: key, Entry: entry, ptxOnly: true}
}

// nativeImage returns nil for an explicitly PTX-only compilation.
func (c *Compilation) nativeImage() ([]byte, error) {
	if c != nil && c.ptxOnly {
		return nil, nil
	}
	return c.CUBIN()
}

// CUBIN returns a copy of the native image compiled by this compilation's
// loader. It rejects a changed or non-native compilation and an absent image.
// The image does not establish that Load succeeded or that a kernel executed.
func (c *Compilation) CUBIN() ([]byte, error) {
	if c != nil && c.loader == nil && len(c.image) > 0 && c.Entry == c.entry {
		return bytes.Clone(c.image), nil
	}
	if c == nil || c.loader == nil {
		return nil, fmt.Errorf("compilation image: missing native loader")
	}
	if err := c.loader.validateCompilation(c); err != nil {
		return nil, fmt.Errorf("compilation image: %w", err)
	}
	image := c.native.CUBIN()
	if len(image) == 0 {
		return nil, fmt.Errorf("compilation image: native image is absent")
	}
	return image, nil
}

func (l *NVRTCLoader) validateCompilation(c *Compilation) error {
	if l == nil || c == nil || c.loader != l || c.native == nil || c.PTX != c.native.PTX() || c.Key != c.native.Key() || c.Entry != c.entry {
		return fmt.Errorf("invalid or changed native compilation")
	}
	return nil
}
