//go:build !tpu

package main

import (
	"errors"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// This kernel is compiled only for an explicit flight-recorder test delay.
// Its independent globaltimer bracket distinguishes measured device delay from
// a host sleep or an asserted duration. It is absent from ordinary serving.
const serveFlightDelayCUDA = `
extern "C" __global__ void ServeFlightDelay(unsigned long long *ticks, unsigned long long ns) {
 unsigned long long begin, now;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
 do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while(now-begin < ns);
 ticks[0]=begin; ticks[1]=now;
}
`

type serveFlightDelay struct {
	mod    *cuda.Module
	kernel *cuda.Kernel
	ticks  cudamem.Slice[uint64]
	host   cudamem.HostAllocation[uint64]
	step   uint64
	ns     uint64
}

func (s *serveStep) newFlightDelay(step, ns uint64) (*serveFlightDelay, error) {
	compiled, err := nvrtcx.Compile(serveFlightDelayCUDA, nvrtcx.WithName("serve_flight_delay.cu"), nvrtcx.WithDeviceArch(s.dev))
	if err != nil {
		return nil, err
	}
	mod, err := loadCUDAProgram(s.dev, compiled)
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("ServeFlightDelay")
	if err != nil {
		return nil, errors.Join(err, mod.Close())
	}
	d := &serveFlightDelay{mod: mod, kernel: fn, step: step, ns: ns, ticks: cudamem.AllocIn[uint64](s.arena, "flight-delay-ticks", 2)}
	if err := s.arena.Err(); err != nil {
		return nil, errors.Join(err, mod.Close())
	}
	err = s.dev.WithContext(func() error { var err error; d.host, err = cudamem.AllocHost[uint64](2); return err })
	if err != nil {
		return nil, errors.Join(err, mod.Close())
	}
	return d, nil
}
func (d *serveFlightDelay) launch(stream *cuda.Stream) error {
	if err := cudalaunch.OwnedKernel(d.kernel).On(stream).Grid(1, 1, 1).Block(1, 1, 1).Launch(d.ticks, d.ns); err != nil {
		return err
	}
	return d.ticks.Ptr().CopyToHostAsyncPtr(unsafe.Pointer(&d.host.Slice()[0]), 16, stream.Raw())
}
func (d *serveFlightDelay) close() error { return errors.Join(d.host.Free(), d.mod.Close()) }
