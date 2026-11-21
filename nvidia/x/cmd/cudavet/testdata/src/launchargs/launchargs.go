package launchargs

import (
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//cuda:cubin ../../../../../isa/sass/testdata/align/align.cubin.hex
type kernels struct {
	scale driver.Function `cuda:"scale4"`
}

//cuda:cubin ../../../../../isa/sass/testdata/asyncbuf.sm121a.cubin.hex
type other struct {
	scale driver.Function `cuda:"scale4"`
}

func check(k kernels, o other, in, out driver.DevicePtr, args []any, pick bool) {
	cuda.RawKernel(k.scale).Launch(in, out, float32(2), int32(1))
	cuda.RawKernel(k.scale).Launch(in, out, float32(2))           // want "launchargs: kernel scale4 has 3 launch arguments, cubin expects 4"
	cuda.RawKernel(k.scale).Launch(in, out, float32(2), int64(1)) // want "launchargs: kernel scale4 argument 4 packs 8 bytes, cubin expects 4"
	cuda.RawKernel(k.scale).Launch(args...)
	cuda.RawKernel(o.scale).Launch(in)
	f := k.scale
	if pick {
		f = o.scale
	}
	cuda.RawKernel(f).Launch(in)

	factor, count := float32(2), int32(1)
	dim := driver.Dim3{X: 1, Y: 1, Z: 1}
	k.scale.LaunchKernel(dim, dim, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&factor), unsafe.Pointer(&count),
	})
	wide := int64(count)
	k.scale.LaunchKernel(dim, dim, 0, 0, []unsafe.Pointer{ // want "launchargs: kernel scale4 argument 4 packs 8 bytes, cubin expects 4"
		unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&factor), unsafe.Pointer(&wide),
	})
	k.scale.LaunchKernel(dim, dim, 0, 0, []unsafe.Pointer{unsafe.Pointer(&in)}) // want "launchargs: kernel scale4 has 1 launch arguments, cubin expects 4"
}

func localArgs(k kernels, in, out driver.DevicePtr, factor float32, wide int64) {
	dim := driver.Dim3{X: 1, Y: 1, Z: 1}
	args := []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&factor), unsafe.Pointer(&wide)}
	k.scale.LaunchKernel(dim, dim, 0, 0, args) // want "launchargs: kernel scale4 argument 4 packs 8 bytes, cubin expects 4"
	runtime.KeepAlive(args)

	mutable := []unsafe.Pointer{unsafe.Pointer(&in)}
	mutable = append(mutable, unsafe.Pointer(&out))
	k.scale.LaunchKernel(dim, dim, 0, 0, mutable)
}
