package cubinalign

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// kernels are the entry points of x/isa/sass/testdata/align/align.cu.
//
//cuda:cubin ../../../../../isa/sass/testdata/align/align.cubin.hex
type kernels struct {
	Scale4        driver.Function `cuda:"scale4"`
	Scale1        driver.Function `cuda:"scale1"`
	Scale4Guarded driver.Function `cuda:"scale4guarded"`
	Missing       driver.Function `cuda:"scale8"`
}

func missing(k kernels, in, out cuda.Slice[float32]) error {
	return cuda.RawKernel(k.Missing).Launch(in, out) // want `cubinalign: kernel scale8 is not in align.cubin.hex`
}

func aligned(k kernels, in, out cuda.Slice[float32]) error {
	n4 := int32(in.Len() / 4)
	return cuda.RawKernel(k.Scale4).Grid(uint32(n4+255)/256, 1, 1).Block(256, 1, 1).
		Launch(in.Slice(0, in.Len()), out, float32(2), n4)
}

// One character away from aligned: the input starts one float in.
func offByOne(k kernels, in, out cuda.Slice[float32]) error {
	n4 := int32(in.Len() / 4)
	return cuda.RawKernel(k.Scale4).Grid(uint32(n4+255)/256, 1, 1).Block(256, 1, 1).
		Launch(in.Slice(1, in.Len()), out, float32(2), n4) // want `cubinalign: in.Slice\(1, in.Len\(\)\) starts 4 bytes into its allocation, but scale4 needs param 0 16-byte aligned: LDG.E.128.CONSTANT at scale4\+0xd0 in align.cubin.hex`
}

func offsetOutput(k kernels, in, out cuda.Slice[float32]) error {
	shifted := out.Slice(2, out.Len())
	return cuda.RawKernel(k.Scale4).Launch(in, shifted, float32(2), int32(in.Len()/4)) // want `shifted starts 8 bytes .* STG.E.128 at scale4\+0x130`
}

// Four floats is 16 bytes, so this offset keeps the alignment.
func wholeVector(k kernels, in, out cuda.Slice[float32]) error {
	return cuda.RawKernel(k.Scale4).Launch(in.Slice(4, in.Len()), out, float32(2), int32(in.Len()/4-1))
}

// scale1 reads one float at a time and needs only 4-byte alignment.
func scalar(k kernels, in, out cuda.Slice[float32]) error {
	return cuda.RawKernel(k.Scale1).Launch(in.Slice(1, in.Len()), out, float32(2), int32(in.Len()-1))
}

// scale4guarded tests both pointers and falls back to scalar code.
func guarded(k kernels, in, out cuda.Slice[float32]) error {
	return cuda.RawKernel(k.Scale4Guarded).Launch(in.Slice(1, in.Len()), out, float32(2), int32(in.Len()-1))
}

// An offset cubinalign cannot compute is not reported.
func unknown(k kernels, in, out cuda.Slice[float32], i int) error {
	return cuda.RawKernel(k.Scale4).Launch(in.Slice(i, in.Len()), out, float32(2), int32(in.Len()/4))
}
