//go:build linux && cupti_physical

package cuptix_test

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/dutycycle"
)

const defaultDutyMetric = "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed"

const (
	dutyWindow   = 400 * time.Millisecond
	dutyPeriod   = 20 * time.Microsecond
	dutyInterval = 1_000_000 // ns between PM samples: 50 periods per sample
	dutyBlock    = 128
	dutyPerSM    = 4
)

// TestPhysicalDutyCycle runs the dutycycle kernel at set tensor-core busy
// fractions and checks that the PM counter's mean over the middle of each
// window tracks the fraction, and that it reads near zero with no kernel
// resident. It is the positive control for every utilization number read
// through this package: a counter that reports range-open time, or
// residency, fails it.
func TestPhysicalDutyCycle(t *testing.T) {
	metric := defaultDutyMetric
	if m := os.Getenv("PM_DUTY_METRIC"); m != "" {
		metric = m
	}
	d, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	})
	cm, err := nvrtc.Compile(dutycycle.Source, nvrtc.WithName("dutycycle.cu"), nvrtc.WithDeviceArch(d), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cm.LoadModule(d)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := mod.Close(); err != nil {
			t.Error(err)
		}
	})
	kernel, err := mod.Function(dutycycle.KernelName)
	if err != nil {
		t.Fatal(err)
	}
	sms, err := d.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	start, err := cuda.Alloc[uint64](d, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { start.Close() })
	sink, err := cuda.Alloc[float32](d, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sink.Close() })

	chip, err := cuptix.ChipName(0)
	if err != nil {
		t.Fatal(err)
	}
	availability, err := cuptix.PMSamplingCounterAvailability(0)
	if err != nil {
		t.Fatal(err)
	}
	host, err := cuptix.NewHostConfig(chip, availability, []string{metric})
	if host != nil {
		t.Cleanup(func() {
			if err := host.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	config := host.ConfigImage()
	schedules, err := dutycycle.Schedules(dutyWindow, dutyPeriod, 1, 0.75, 0.5, 0.25, 0)
	if err != nil {
		t.Fatal(err)
	}

	// read samples the metric while run executes and returns its mean over
	// the middle half of the window run spans.
	read := func(name string, run func() error) float64 {
		t.Helper()
		sess, err := cuptix.NewPMSamplingSession(cuptix.PMSamplingConfig{ConfigImage: config, MetricNames: []string{metric}, MaxSamples: 65536, SamplingInterval: dutyInterval, TriggerMode: cuptix.TriggerModeTimeInterval, AppendMode: cuptix.AppendModeKeepOldest})
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := sess.Close(); err != nil {
				t.Error(err)
			}
		}()
		if err := sess.Start(); err != nil {
			t.Fatal(err)
		}
		t0, err := cuptix.Timestamp()
		if err != nil {
			t.Fatal(err)
		}
		if err := run(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		t1, err := cuptix.Timestamp()
		if err != nil {
			t.Fatal(err)
		}
		if err := sess.Stop(); err != nil {
			t.Fatal(err)
		}
		decoded, err := sess.Decode()
		if err != nil {
			t.Fatal(err)
		}
		if decoded.Overflow || decoded.StopReason != cuptix.DecodeStopReasonEndOfRecords {
			t.Fatalf("%s: incomplete capture: %+v", name, decoded)
		}
		image := sess.CounterData()
		var samples []dutycycle.Interval
		for i := uint(0); i < decoded.Info.NumCompletedSamples; i++ {
			span, err := sess.SampleInfo(i)
			if err != nil {
				t.Fatal(err)
			}
			values, err := host.Evaluate(image, i)
			if err != nil {
				t.Fatal(err)
			}
			samples = append(samples, dutycycle.Interval{Start: span.StartTimestamp, End: span.EndTimestamp, Value: values[0]})
		}
		q := (t1 - t0) / 4
		mean, n, err := dutycycle.Mean(samples, t0+q, t1-q)
		if err != nil {
			t.Fatalf("%s: %v (%d samples over [%d, %d])", name, err, len(samples), t0, t1)
		}
		t.Logf("%s: %s = %.3f, mean of %d samples in the middle half of %.1f ms", name, metric, mean, n, float64(t1-t0)/1e6)
		return mean
	}

	idle := func() error {
		time.Sleep(dutyWindow)
		return nil
	}
	launch := func(s dutycycle.Schedule) func() error {
		return func() error {
			if err := start.CopyFromHost([]uint64{0}); err != nil {
				return err
			}
			if err := cuda.OwnedKernel(kernel).Grid(uint32(sms*dutyPerSM), 1, 1).Block(dutyBlock, 1, 1).Launch(start, uint64(s.Window), uint64(s.Period), uint64(s.Busy), sink); err != nil {
				return err
			}
			return sink.CopyToHost(make([]float32, 1)) // waits for the kernel
		}
	}

	idleBefore := read("idle before", idle)
	var points []dutycycle.Point
	for _, s := range schedules {
		m := read(fmt.Sprintf("fraction %.2f", s.Fraction()), launch(s))
		points = append(points, dutycycle.Point{Set: s.Fraction(), Measured: m})
	}
	idleAfter := read("idle after", idle)
	idleMean := max(idleBefore, idleAfter)
	if err := dutycycle.Check(points, idleMean, dutycycle.DefaultTolerance); err != nil {
		t.Fatalf("%s: %v (points %+v, idle %.3f)", metric, err, points, idleMean)
	}
}
