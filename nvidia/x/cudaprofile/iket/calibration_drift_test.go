package iket_test

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// slewClock is a synthetic host CLOCK_MONOTONIC that NTP slews against the
// device %globaltimer. Device ticks are raw nanoseconds; the host clock
// advances (1 + ppm*1e-6) host nanoseconds per raw nanosecond.
type slewClock struct {
	hostBase uint64 // host reading at raw 0
	devBase  uint64 // %globaltimer reading at raw 0
	ppm      float64
}

// host returns the host clock reading at raw time r.
func (c slewClock) host(r int64) uint64 {
	return uint64(int64(c.hostBase) + int64(math.Round(float64(r)*(1+c.ppm*1e-6))))
}

// tick returns the 32 ns quantized %globaltimer reading at raw time r.
func (c slewClock) tick(r int64) uint64 {
	return (uint64(int64(c.devBase)+r) / 32) * 32
}

// calibrate takes 32 back-to-back bracketed samples starting at raw time r0,
// shaped like serve's calibrateDeviceGlobaltimerSamples on the GB10: a 6.6 us
// host bracket every 13 us, about 0.42 ms in all.
func (c slewClock) calibrate(t *testing.T, r0 int64) iket.ClockCalibration {
	t.Helper()
	samples := make([]iket.ClockSample, 32)
	for i := range samples {
		r := r0 + int64(i)*13_000
		samples[i] = iket.ClockSample{
			HostBeforeNs: c.host(r),
			DeviceTick:   c.tick(r + 3_300),
			HostAfterNs:  c.host(r + 6_600),
		}
	}
	cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 32})
	if err != nil {
		t.Fatalf("CalibrateFromSamples: %v", err)
	}
	return cal
}

// step returns a decode step whose one kernel runs in raw time
// [end-800us, end], whose host launch returns launchLead before the kernel
// starts, and whose host stream synchronize returns syncLag after it ends.
// A negative launchLead or syncLag is a real causal violation.
func (c slewClock) step(cal iket.ClockCalibration, end, launchLead, syncLag int64) *iket.CausalStepStitch {
	return &iket.CausalStepStitch{
		StepID:          "decode",
		StepExternalID:  7,
		HostStartNs:     c.host(end - 1_000_000),
		HostLaunchEndNs: c.host(end - 800_000 - launchLead),
		HostEndNs:       c.host(end + syncLag),
		Calibration:     cal,
		Kernels: []iket.StitchedKernel{{
			Name:            "ServeArgmax",
			ExternalID:      7,
			DeviceStartTick: c.tick(end - 800_000),
			DeviceEndTick:   c.tick(end),
		}},
	}
}

// TestCausalStitchHostClockSlew reproduces the GB10 failure: CLOCK_MONOTONIC
// slewed -90 ppm against %globaltimer, one sub-millisecond calibration at
// session setup, and a decode step 0.5 s later whose kernel ends 10 us before
// the host synchronize returns. The scale=1 mapping runs 45 us ahead of the
// host clock by then, far beyond the 3.3 us calibration-time uncertainty.
func TestCausalStitchHostClockSlew(t *testing.T) {
	clk := slewClock{hostBase: 2_471_185_000_000_000, devBase: 1_762_000_000_000_000, ppm: -90}
	cal := clk.calibrate(t, 0)
	if cal.Scale != 1 || cal.UncertaintyNs > 4_000 {
		t.Fatalf("calibration Scale=%v UncertaintyNs=%d, want 1 and about 3.3 us", cal.Scale, cal.UncertaintyNs)
	}

	tests := []struct {
		name       string
		end        int64 // raw kernel end, relative to calibration
		launchLead int64
		syncLag    int64
		wantErr    string
	}{
		{"near_calibration", 1_000_000, 20_000, 10_000, ""},
		{"slewed_0.5s", 500_000_000, 20_000, 10_000, ""},
		{"slewed_2s", 2_000_000_000, 20_000, 10_000, ""},
		// Before the calibration the mapping runs behind the host clock,
		// so the launch bound is the one the slew pushes on.
		{"before_calibration", -500_000_000, 20_000, 10_000, ""},
		// Device end 200 us after the host synchronize returned: a causal
		// violation larger than the 0.5 s drift budget (50 us) plus the
		// slew it must absorb (45 us).
		{"end_violation_0.5s", 500_000_000, 20_000, -200_000, "exceeds host step end"},
		{"end_violation_near_calibration", 1_000_000, 20_000, -20_000, "exceeds host step end"},
		// Kernel start 200 us before its host launch returned.
		{"launch_violation_before_calibration", -500_000_000, -200_000, 10_000, "precedes host launch"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := clk.step(cal, tt.end, tt.launchLead, tt.syncLag).Validate()
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("Validate: %v", err)
				}
				return
			}
			if !errors.Is(err, iket.ErrCausalStitchViolation) || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Validate = %v, want ErrCausalStitchViolation %q", err, tt.wantErr)
			}
		})
	}
}

// TestClockTimelineHostClockSlew fits the -90 ppm slew across two
// calibrations 3 s apart, checked against the synthetic host clock rather
// than anything derived from %globaltimer.
func TestClockTimelineHostClockSlew(t *testing.T) {
	clk := slewClock{hostBase: 2_471_185_000_000_000, devBase: 1_762_000_000_000_000, ppm: -90}
	cal0 := clk.calibrate(t, 0)
	cal3 := clk.calibrate(t, 3_000_000_000)
	tl, err := iket.NewClockTimeline([]iket.ClockCalibration{cal3, cal0}, iket.CalibrationConfig{})
	if err != nil {
		t.Fatalf("NewClockTimeline: %v", err)
	}
	if !tl.DriftFitted || tl.Scale == 1 || math.Abs(tl.FittedDriftPPM-clk.ppm) > 0.5 {
		t.Fatalf("timeline DriftFitted=%v Scale=%v FittedDriftPPM=%.3f, want fitted %.0f ppm", tl.DriftFitted, tl.Scale, tl.FittedDriftPPM, clk.ppm)
	}

	tests := []struct {
		name     string
		raw      int64
		wantBase uint64
	}{
		{"after_last", 3_500_000_000, cal3.HostBaseNs},
		{"near_first", 300_000_000, cal0.HostBaseNs},
		{"nearer_last", 2_000_000_000, cal3.HostBaseNs},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hostNs := clk.host(tt.raw)
			cal := tl.At(hostNs)
			if cal.HostBaseNs != tt.wantBase {
				t.Fatalf("At(%d).HostBaseNs = %d, want nearest anchor %d", hostNs, cal.HostBaseNs, tt.wantBase)
			}
			// The bound still grows at 100 ppm from the nearest anchor.
			elapsed := float64(absDiff(hostNs, tt.wantBase))
			wantU := cal.UncertaintyNs + uint64(math.Ceil(elapsed*iket.DefaultMaxDriftPpm/1e6))
			if got := cal.UncertaintyAtNs(hostNs); got != wantU {
				t.Fatalf("UncertaintyAtNs = %d, want %d", got, wantU)
			}
			// The fitted scale tracks the host clock; scale=1 would be
			// off by 90 ppm of the elapsed time.
			if errNs := absDiff(cal.MapTimestamp(clk.tick(tt.raw)), hostNs); errNs > 1_000 {
				t.Fatalf("mapped error %d ns, want <= 1000 ns", errNs)
			}

			if err := clk.step(cal, tt.raw, 20_000, 10_000).Validate(); err != nil {
				t.Fatalf("Validate: %v", err)
			}
			err := clk.step(cal, tt.raw, 20_000, -200_000).Validate()
			if !errors.Is(err, iket.ErrCausalStitchViolation) || !strings.Contains(err.Error(), "exceeds host step end") {
				t.Fatalf("Validate(violation) = %v, want ErrCausalStitchViolation exceeding host step end", err)
			}
		})
	}
}

// TestClockTimelineShortSpanUnfitted checks that two calibrations 0.45 s
// apart, as serve takes them, do not fit Scale: the span is under
// DefaultMinFitSpanNs.
func TestClockTimelineShortSpanUnfitted(t *testing.T) {
	clk := slewClock{hostBase: 2_471_185_000_000_000, devBase: 1_762_000_000_000_000, ppm: -90}
	cals := []iket.ClockCalibration{clk.calibrate(t, 0), clk.calibrate(t, 450_000_000)}
	tl, err := iket.NewClockTimeline(cals, iket.CalibrationConfig{})
	if err != nil {
		t.Fatalf("NewClockTimeline: %v", err)
	}
	if tl.DriftFitted || tl.Scale != 1 {
		t.Fatalf("DriftFitted=%v Scale=%v, want unfitted with Scale 1 (span %d ns)", tl.DriftFitted, tl.Scale, tl.SpanNs)
	}
	if cal := tl.At(clk.host(500_000_000)); cal.Scale != 1 || cal.DriftBoundPPM != iket.DefaultMaxDriftPpm {
		t.Fatalf("At Scale=%v DriftBoundPPM=%v, want 1 and %v", cal.Scale, cal.DriftBoundPPM, iket.DefaultMaxDriftPpm)
	}
}

func absDiff(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return b - a
}
