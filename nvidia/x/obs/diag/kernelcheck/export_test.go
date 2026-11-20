package kernelcheck

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// WithoutNativeDecode makes CheckStatic disassemble with nvdisasm for the
// rest of t, as on a host without native ISA tables.
func WithoutNativeDecode(t testing.TB) {
	old := decodeFunction
	decodeFunction = func([]byte, string) (*sass.Disassembly, error) { return nil, cuda.ErrUnsupported }
	t.Cleanup(func() { decodeFunction = old })
}
