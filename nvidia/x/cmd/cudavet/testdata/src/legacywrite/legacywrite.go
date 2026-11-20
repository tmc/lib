package legacywrite

import (
	"github.com/tmc/lib/nvidia/cublas"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func bad(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	cuda.RawKernel(f).On(s).Launch(p) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func synced(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	driver.CtxSynchronize()
	cuda.RawKernel(f).On(s).Launch(p)
}

func async(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8Async(0, 4, s.Raw())
	cuda.RawKernel(f).On(s).Launch(p)
}

func blocking(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStream()
	p.MemsetD8(0, 4)
	cuda.RawKernel(f).On(s).Launch(p)
}

func raw(f driver.Function, p driver.DevicePtr, host []float32) {
	s, _ := driver.NewStream(driver.StreamNonBlocking)
	p.CopyFromHost(host)
	args := []unsafe.Pointer{unsafe.Pointer(&p)}
	f.LaunchKernel(driver.Dims(1, 1, 1), driver.Dims(1, 1, 1), 0, s, args) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func conditional(d *cuda.Device, f driver.Function, p driver.DevicePtr, wait bool) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	if wait {
		driver.CtxSynchronize()
	}
	cuda.RawKernel(f).On(s).Launch(p) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func deferred(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	defer driver.CtxSynchronize()
	cuda.RawKernel(f).On(s).Launch(p) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func unrelated(d *cuda.Device, f driver.Function, p, q driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	cuda.RawKernel(f).On(s).Launch(q)
}

func bothPaths(d *cuda.Device, f driver.Function, p driver.DevicePtr, wait bool) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	if wait {
		driver.CtxSynchronize()
	} else {
		driver.CtxSynchronize()
	}
	cuda.RawKernel(f).On(s).Launch(p)
}

func launchStreamSync(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	s.Raw().Synchronize()
	cuda.RawKernel(f).On(s).Launch(p) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func unknown(s *cuda.Stream, f driver.Function, p driver.DevicePtr) {
	p.MemsetD8(0, 4)
	cuda.RawKernel(f).On(s).Launch(p)
}

func library(h cublas.Handle, p, q driver.DevicePtr, host []float32) {
	s, _ := driver.NewStream(driver.StreamNonBlocking)
	h.SetStream(s)
	p.CopyFromHost(host)
	a := float32(1)
	h.Saxpy(4, &a, p, 1, q, 1) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func slice(d *cuda.Device, f driver.Function, p cuda.Slice[float32], host []float32) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.CopyFromHost(host)
	cuda.RawKernel(f).On(s).Launch(p) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func legacySync(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	driver.Stream(0).Synchronize()
	cuda.RawKernel(f).On(s).Launch(p)
}

func extended(f driver.Function, p driver.DevicePtr) {
	s, _ := driver.NewStream(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	config := driver.LaunchConfig{HStream: s}
	f.LaunchKernelEx(&config, []unsafe.Pointer{unsafe.Pointer(&p)}) // want `p is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream`
}

func wait() { driver.CtxSynchronize() }

func helper(d *cuda.Device, f driver.Function, p driver.DevicePtr) {
	s, _ := d.NewStreamWithFlags(driver.StreamNonBlocking)
	p.MemsetD8(0, 4)
	wait()
	cuda.RawKernel(f).On(s).Launch(p)
}
