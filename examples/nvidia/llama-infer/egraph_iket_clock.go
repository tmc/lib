package main

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// The timestamp kernels -egraph-iket adds to the decode module, after
// [cudalower.IKETScopePrelude], whose iket_now reads %globaltimer (or, under
// host emulation, the host clock). eg_iket_stamp writes one reading to
// out[slot]; eg_iket_ticks writes n readings a few cycles apart, whose
// differences give the timer's tick.
const (
	egraphIKETStampName = "eg_iket_stamp"
	egraphIKETTicksName = "eg_iket_ticks"
	egraphIKETStampCUDA = `
extern "C" __global__ void eg_iket_stamp(iket_u64* out, int slot) {
	if (threadIdx.x == 0 && blockIdx.x == 0) {
		out[slot] = iket_now();
	}
}

extern "C" __global__ void eg_iket_ticks(iket_u64* out, int n) {
	if (threadIdx.x == 0 && blockIdx.x == 0) {
		for (int i = 0; i < n; i++) {
			iket_u64 c0 = iket_clock64();
			while (iket_clock64() - c0 < (iket_u64)((i & 7) * 8)) {
			}
			out[i] = iket_now();
		}
	}
}
`
)

// egraphIKETStampSlots is the length of the timestamp buffer: the tick
// samples, of which a step's brackets use the first few.
const egraphIKETStampSlots = 512

// An egraphClock maps the two clocks a capture reads, the device's
// %globaltimer and the host's CLOCK_MONOTONIC, to Unix wall-clock
// nanoseconds, so an export carries the time it was captured.
//
// %globaltimer has no defined epoch, and CLOCK_MONOTONIC counts from boot;
// spans timed by either land decades in the past in a trace viewer, which
// is why the L4 traces had to be sent with otlpsend -rebase-now. The clock
// maps a device reading to CLOCK_MONOTONIC by a calibration from bracketed
// samples taken when the capture starts and again when it ends, so the fit
// spans the capture, then adds wallNs, the Unix time less CLOCK_MONOTONIC
// measured once at the start.
//
// The zero egraphClock maps every reading to itself.
type egraphClock struct {
	cal     iket.ClockCalibration
	samples []iket.ClockSample
	tickNs  uint64 // the device timer's measured tick, 0 if unknown
	wallNs  int64
}

// device returns device reading ts as Unix nanoseconds.
func (c *egraphClock) device(ts uint64) uint64 {
	return uint64(int64(c.cal.MapTimestamp(ts)) + c.wallNs)
}

// host returns CLOCK_MONOTONIC reading ns as Unix nanoseconds.
func (c *egraphClock) host(ns uint64) uint64 { return uint64(int64(ns) + c.wallNs) }

// calibrated reports whether c maps readings to wall-clock time.
func (c *egraphClock) calibrated() bool { return c.wallNs != 0 }

// attrs returns the session span's description of c: its calibration, the
// wall-clock offset, and which clock the spans' times are on.
func (c *egraphClock) attrs() map[string]any {
	if !c.calibrated() {
		return map[string]any{"clock.domain": "device_globaltimer"}
	}
	a := c.cal.SessionSpanAttrs()
	a["clock.domain"] = "unix_wall"
	a["clock.calibration"] = "globaltimer_monotonic_bracket"
	a["clock.wall_offset_ns"] = c.wallNs
	return a
}

// monotonic reads CLOCK_MONOTONIC, or returns 0 off Unix, where
// [egraphIKET.calibrate] fails first.
func monotonic() uint64 {
	ns, err := iket.MonotonicNanos()
	if err != nil {
		return 0
	}
	return ns
}

// wallOffset returns the Unix time less CLOCK_MONOTONIC, from the reading
// of the Unix clock bracketed most tightly by two monotonic readings.
func wallOffset() int64 {
	var best int64
	var rtt uint64
	for i := range 16 {
		m0 := monotonic()
		u := time.Now().UnixNano()
		m1 := monotonic()
		if i == 0 || m1-m0 < rtt {
			rtt = m1 - m0
			best = u - int64(m0+(m1-m0)/2)
		}
	}
	return best
}

// calibrate measures the device timer's tick and adds a set of bracketed
// clock samples to ik.clock, then calibrates from every set so far. alloc
// calls it once at the start of a capture and writeEgraphIKET once at the
// end. It launches the timestamp kernels on the default stream.
func (ik *egraphIKET) calibrate() error {
	if _, err := iket.MonotonicNanos(); err != nil {
		return fmt.Errorf("e-graph iket clock: %w", err)
	}
	c := &ik.clock
	host := make([]uint64, egraphIKETStampSlots)
	err := ik.dev.WithContext(func() error {
		if c.tickNs == 0 {
			if err := cudalaunch.Kernel(ik.ticksFn).Grid(1, 1, 1).Block(32, 1, 1).Launch(ik.stamps.Ptr(), int32(len(host))); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if err := ik.stamps.CopyToHost(host); err != nil {
				return err
			}
			c.tickNs = iket.ResolveTickQuantumFromTimestamps(host)
		}
		for range iket.DefaultCalibrationSamples {
			h0 := monotonic()
			if err := cudalaunch.Kernel(ik.stampFn).Grid(1, 1, 1).Block(1, 1, 1).Launch(ik.stamps.Ptr(), int32(0)); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			h1 := monotonic()
			if err := ik.stamps.Slice(0, 1).CopyToHost(host[:1]); err != nil {
				return err
			}
			c.samples = append(c.samples, iket.ClockSample{HostStartNs: h0, DeviceTick: host[0], HostEndNs: h1})
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("e-graph iket clock: %w", err)
	}
	if c.cal, err = iket.CalibrateFromSamples(c.samples, iket.CalibrationConfig{TimerTickNs: c.tickNs}); err != nil {
		return fmt.Errorf("e-graph iket clock: %w", err)
	}
	if c.wallNs == 0 {
		c.wallNs = wallOffset()
	}
	return nil
}

// allocStamps allocates the timestamp buffer on ik.dev and looks up the
// timestamp kernels in eg's module.
func (ik *egraphIKET) allocStamps(eg *egraphDecoder) error {
	var ok bool
	if ik.stampFn, ok = eg.fns[egraphIKETStampName]; !ok {
		return fmt.Errorf("e-graph iket: no %s kernel", egraphIKETStampName)
	}
	if ik.ticksFn, ok = eg.fns[egraphIKETTicksName]; !ok {
		return fmt.Errorf("e-graph iket: no %s kernel", egraphIKETTicksName)
	}
	var err error
	if ik.stamps, err = cudamem.Alloc[uint64](ik.dev, egraphIKETStampSlots); err != nil {
		return fmt.Errorf("alloc e-graph iket timestamps: %w", err)
	}
	return nil
}
