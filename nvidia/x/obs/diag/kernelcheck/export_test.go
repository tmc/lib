package kernelcheck

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// WithoutNativeDecode returns c set to disassemble with nvdisasm, as on a
// host without native ISA tables.
func WithoutNativeDecode(c Checker) Checker {
	c.decode = func([]byte, string) (*sass.Disassembly, error) { return nil, cuda.ErrUnsupported }
	return c
}
