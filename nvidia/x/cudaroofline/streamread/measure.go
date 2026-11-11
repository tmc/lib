package streamread

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// A Sweep says what [Run] measures.
type Sweep struct {
	BufferBytes uint64   // bytes read per timed launch; a multiple of 16
	Runs        int      // timed launches per point, after one warmup
	Configs     []Config // geometries measured at each SM count
	SMs         []int    // SM counts; see SMCounts
	Granularity cudagreen.Granularity
}

// Run measures every (SM count, config) point of sw on dev and returns one
// [cudaroofline.BandwidthPoint] per point. A point on the whole device runs
// in the primary context. A point on fewer SMs runs in a green context of
// that size, and only after [cudagreen.Partitions.Verify] has shown, from
// the device, that work on it stays on that many SMs: bandwidth from a
// partition that leaked is a full-device number with the wrong label.
//
// cubin is [Source] compiled for dev. The caller must hold the GPU and have
// called driver.Init; the calling goroutine must be locked to its thread.
func Run(dev driver.Device, cubin []byte, sw Sweep) ([]cudaroofline.BandwidthPoint, error) {
	if sw.BufferBytes == 0 || sw.BufferBytes%16 != 0 {
		return nil, fmt.Errorf("streamread: buffer %d bytes not a positive multiple of 16", sw.BufferBytes)
	}
	if sw.Runs <= 0 || len(sw.Configs) == 0 || len(sw.SMs) == 0 {
		return nil, errors.New("streamread: empty sweep")
	}
	for _, c := range sw.Configs {
		if err := c.Validate(); err != nil {
			return nil, err
		}
	}
	total, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return nil, fmt.Errorf("streamread: sm count: %w", err)
	}
	var out []cudaroofline.BandwidthPoint
	for _, k := range sw.SMs {
		var pts []cudaroofline.BandwidthPoint
		if k == int(total) {
			pts, err = runPrimary(dev, cubin, sw)
		} else {
			pts, err = runPartition(dev, int(total), k, cubin, sw)
		}
		if err != nil {
			return nil, fmt.Errorf("streamread: %d SMs: %w", k, err)
		}
		out = append(out, pts...)
	}
	return out, nil
}

func runPrimary(dev driver.Device, cubin []byte, sw Sweep) ([]cudaroofline.BandwidthPoint, error) {
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		return nil, err
	}
	defer dev.PrimaryCtxRelease()
	total, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return nil, err
	}
	if err := ctx.SetCurrent(); err != nil {
		return nil, err
	}
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	return measure(ctx, s, int(total), cubin, sw)
}

func runPartition(dev driver.Device, total, k int, cubin []byte, sw Sweep) ([]cudaroofline.BandwidthPoint, error) {
	arch, err := Arch(dev)
	if err != nil {
		return nil, err
	}
	plan, err := cudagreen.ComputePlan(arch, total, sw.Granularity, []cudagreen.Spec{
		{Role: cudagreen.RoleCompute, MinSMs: k, Fraction: float64(k) / float64(total)},
	})
	if err != nil {
		return nil, err
	}
	if got := plan.Partitions[0].SMs; got != k {
		return nil, fmt.Errorf("plan gives %d SMs, want %d", got, k)
	}
	p, err := cudagreen.Open(dev, plan)
	if err != nil {
		return nil, err
	}
	defer p.Close()
	if _, err := p.Verify(0); err != nil {
		return nil, fmt.Errorf("partition check: %w", err)
	}
	ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(0))
	if err != nil {
		return nil, err
	}
	return measure(ctx, p.Stream(0), k, cubin, sw)
}

// measure times every config of sw on sms SMs on stream s of ctx, over a
// buffer allocated in ctx.
func measure(ctx driver.Context, s driver.Stream, sms int, cubin []byte, sw Sweep) (_ []cudaroofline.BandwidthPoint, err error) {
	if err := ctx.SetCurrent(); err != nil {
		return nil, err
	}
	mod, err := driver.ModuleLoadData(cubin)
	if err != nil {
		return nil, fmt.Errorf("load: %w", err)
	}
	defer mod.Close()
	buf, err := driver.MemAllocBytes(uint(sw.BufferBytes))
	if err != nil {
		return nil, fmt.Errorf("alloc %d bytes: %w", sw.BufferBytes, err)
	}
	defer buf.Free()
	if err := buf.MemsetD32(0x01010101, uint(sw.BufferBytes/4)); err != nil {
		return nil, err
	}
	sink, err := driver.MemAllocBytes(4)
	if err != nil {
		return nil, err
	}
	defer sink.Free()
	start, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer start.Close()
	stop, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer stop.Close()

	var out []cudaroofline.BandwidthPoint
	for _, c := range sw.Configs {
		fn, err := mod.Function(KernelName(c.Unroll))
		if err != nil {
			return nil, err
		}
		src, n16, snk := buf, sw.BufferBytes/16, sink
		args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&n16), unsafe.Pointer(&snk)}
		grid := driver.Dim3{X: uint32(c.Grid(sms)), Y: 1, Z: 1}
		block := driver.Dim3{X: uint32(c.Block), Y: 1, Z: 1}
		gbps := make([]float64, 0, sw.Runs)
		for i := -1; i < sw.Runs; i++ { // i == -1 is the warmup
			if err := start.Record(s); err != nil {
				return nil, err
			}
			if err := fn.LaunchKernel(grid, block, 0, s, args); err != nil {
				return nil, fmt.Errorf("launch %+v: %w", c, err)
			}
			if err := stop.Record(s); err != nil {
				return nil, err
			}
			if err := stop.Synchronize(); err != nil {
				return nil, fmt.Errorf("run %+v: %w", c, err)
			}
			ms, err := start.ElapsedTime(stop)
			if err != nil {
				return nil, err
			}
			if i >= 0 {
				gbps = append(gbps, float64(sw.BufferBytes)/(float64(ms)*1e6))
			}
		}
		lo, med, hi, err := Summary(gbps)
		if err != nil {
			return nil, err
		}
		out = append(out, cudaroofline.BandwidthPoint{
			SMs: sms, BytesInFlightPerSM: c.BytesInFlightPerSM(), Runs: sw.Runs,
			MinGBps: lo, MedianGBps: med, MaxGBps: hi,
		})
	}
	return out, nil
}

// Arch returns dev's architecture as sm_XY, the form cudaroofline keys
// ceilings by.
func Arch(dev driver.Device) (string, error) {
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return "", fmt.Errorf("streamread: compute capability: %w", err)
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return "", fmt.Errorf("streamread: compute capability: %w", err)
	}
	return fmt.Sprintf("sm_%d%d", major, minor), nil
}
