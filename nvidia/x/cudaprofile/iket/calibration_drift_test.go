package iket_test

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// slewClock is a synthetic host CLOCK_MONOTONIC that NTP slews against
// CLOCK_MONOTONIC_RAW and the device %globaltimer. Times are raw
// nanoseconds r. The host clock runs at 1 + slew(r)*1e-6, where slew is ppm,
// plus decayPPM decaying with time constant tauNs (the kernel PLL slewing
// out a pending offset), plus jumpPPM from jumpAt on (an NTP frequency
// update). The device runs devPPM fast against the raw clock.
type slewClock struct {
	hostBase uint64 // host reading at raw 0
	devBase  uint64 // %globaltimer reading at raw 0
	ppm      float64

	decayPPM float64
	tauNs    float64
	jumpAt   int64
	jumpPPM  float64
	devPPM   float64
	raw      bool // samples and steps carry CLOCK_MONOTONIC_RAW readings
	// edgeRead places each calibration's device read 300 ns from one
	// edge of its 6.6 us bracket, alternating edges by whole second of
	// r0, instead of at the bracket's middle.
	edgeRead bool
}

// rawBase is the CLOCK_MONOTONIC_RAW reading at raw 0.
const rawBase = 2_471_100_000_000_000

// host returns the host clock reading at raw time r.
func (c slewClock) host(r int64) uint64 {
	x := float64(r)
	slewed := c.ppm * x
	if c.decayPPM != 0 {
		slewed += c.decayPPM * c.tauNs * (1 - math.Exp(-x/c.tauNs))
	}
	if c.jumpPPM != 0 && r > c.jumpAt {
		slewed += c.jumpPPM * float64(r-c.jumpAt)
	}
	return uint64(int64(c.hostBase) + r + int64(math.Round(slewed*1e-6)))
}

// rawNs returns the CLOCK_MONOTONIC_RAW reading at raw time r.
func (c slewClock) rawNs(r int64) uint64 { return uint64(rawBase + r) }

// tick returns the 32 ns quantized %globaltimer reading at raw time r.
func (c slewClock) tick(r int64) uint64 {
	dev := int64(c.devBase) + r + int64(math.Round(float64(r)*c.devPPM*1e-6))
	return (uint64(dev) / 32) * 32
}

// calibrate fits 32 back-to-back bracketed samples starting at raw time r0,
// shaped like serve's calibrateDeviceGlobaltimerSamples on the GB10: a 6.6 us
// host bracket every 13 us, about 0.42 ms in all.
func (c slewClock) calibrate(t *testing.T, r0 int64) iket.ClockCalibration {
	t.Helper()
	cal, err := iket.CalibrateFromSamples(c.samples(r0), iket.CalibrationConfig{TimerTickNs: 32})
	if err != nil {
		t.Fatalf("CalibrateFromSamples: %v", err)
	}
	return cal
}

// samples returns the 32 bracketed samples calibrate fits.
func (c slewClock) samples(r0 int64) []iket.ClockSample {
	samples := make([]iket.ClockSample, 32)
	for i := range samples {
		r := r0 + int64(i)*13_000
		read := int64(3_300)
		if c.edgeRead {
			read = 300 + 6_000*(r0/1_000_000_000%2)
		}
		samples[i] = iket.ClockSample{
			HostBeforeNs: c.host(r),
			DeviceTick:   c.tick(r + read),
			HostAfterNs:  c.host(r + 6_600),
		}
		if c.raw {
			samples[i].HostRawStartNs = c.rawNs(r + 30)
			samples[i].HostRawEndNs = c.rawNs(r + 6_570)
		}
	}
	return samples
}

// step returns a decode step whose one kernel runs in raw time
// [end-800us, end], whose host launch returns launchLead before the kernel
// starts, and whose host stream synchronize returns syncLag after it ends.
// A negative launchLead or syncLag is a real causal violation.
func (c slewClock) step(cal iket.ClockCalibration, end, launchLead, syncLag int64) *iket.CausalStepStitch {
	st := &iket.CausalStepStitch{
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
	if c.raw {
		// As iket.ReadHostInstant: monotonic, raw, monotonic, 30 ns apart.
		e := end + syncLag
		st.HostEndNs = c.host(e + 30)
		st.HostEndRawNs = c.rawNs(e)
		st.HostEndRawErrNs = c.host(e+30) - c.host(e-30)
	}
	return st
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

// gb10Clock is the slew measured on the GB10: a -60 ppm frequency
// correction plus about -30 ppm of offset slew decaying over 256 s.
func gb10Clock(raw bool) slewClock {
	return slewClock{
		hostBase: 2_471_185_000_000_000, devBase: 1_762_000_000_000_000,
		ppm: -60, decayPPM: -30, tauNs: 256e9, devPPM: 0.03, raw: raw,
	}
}

// runSession runs decode steps every 0.5 s for 62 s, recalibrating whenever
// cs says one is due, and returns the uncertainty applied at each step's host
// end, indexed by step. Each step's launch returns 20 us before its kernel
// starts and its synchronize 10 us after it ends.
func runSession(t *testing.T, clk slewClock, cs *iket.ClockSession) []uint64 {
	t.Helper()
	return runSessionLags(t, clk, cs, 20_000, 10_000)
}

func runSessionLags(t *testing.T, clk slewClock, cs *iket.ClockSession, launchLead, syncLag int64) []uint64 {
	t.Helper()
	var us []uint64
	for end := int64(1_000_000); end <= 62_000_000_000; end += 500_000_000 {
		if cs.Due(clk.host(end - 1_000_000)) {
			if err := cs.Add(clk.calibrate(t, end-1_000_000)); err != nil {
				t.Fatalf("Add: %v", err)
			}
		}
		cal, _ := cs.At(clk.host(end))
		st := clk.step(cal, end, launchLead, syncLag)
		if err := st.Validate(); err != nil {
			t.Fatalf("step at %.1f s: Validate: %v", float64(end)/1e9, err)
		}
		us = append(us, st.DeviceToHostGap.UncertaintyNs)
	}
	return us
}

// TestClockSessionRecalibrates checks that recalibrating every 5 s (the
// second at 2 s) keeps the budget bound within 5 s of drift (500 us at
// 100 ppm) of the base uncertainty for a whole minute. With one calibration
// it reaches 6 ms.
func TestClockSessionRecalibrates(t *testing.T) {
	clk := gb10Clock(false)
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	us := runSession(t, clk, cs)
	// Due is checked once per 0.5 s step, so the intervals come out at
	// 2.5 s and then 5.5 s.
	if n := cs.Len(); n < 12 || n > 14 {
		t.Fatalf("session has %d calibrations after 62 s, want one at 0 s, about 2 s, then about every 5 s (12-14)", n)
	}
	base := clk.calibrate(t, 0).UncertaintyNs
	limit := base + 501_000
	for i, u := range us {
		if u > limit {
			t.Fatalf("step %d (%.1f s) uncertainty %d ns, want <= %d ns", i, float64(i)/2, u, limit)
		}
	}
	t.Logf("base %d ns, max %d ns over 62 s with %d calibrations", base, slices.Max(us), cs.Len())
}

// TestClockSessionRawSlewBound checks that raw readings keep the bound
// near the base uncertainty: the slew is measured, so only the device rate
// against the raw clock is budgeted. A 40 us causal violation, which the
// 100 ppm budget alone would accept 2.5 s from an anchor, is refused.
func TestClockSessionRawSlewBound(t *testing.T) {
	discrete := gb10Clock(true)
	discrete.devPPM = 20 // a discrete GPU's own oscillator
	for _, tt := range []struct {
		name string
		clk  slewClock
	}{
		{"gb10", gb10Clock(true)},
		{"discrete_device_20ppm", discrete},
	} {
		t.Run(tt.name, func(t *testing.T) {
			clk := tt.clk
			cs := iket.NewClockSession(iket.CalibrationConfig{})
			us := runSession(t, clk, cs)
			base := clk.calibrate(t, 0).UncertaintyNs
			// The rest is the slew extrapolated from the previous
			// interval (the offset slew decays) and 0.5-0.7 ppm of
			// device rate over up to 5 s.
			late := us[len(us)/2:] // the last 31 s
			if m := slices.Max(late); m > 12_000 {
				t.Fatalf("max uncertainty over the last 31 s %d ns, want <= 12000 ns (base %d ns)", m, base)
			}
			// Before the first fit, at 2 s, the bound is the measured
			// slew plus 100 ppm for the device oscillator.
			if m := slices.Max(us); m > 400_000 {
				t.Fatalf("max uncertainty %d ns, want <= 400000 ns", m)
			}
			t.Logf("base %d ns, max %d ns over the last 31 s, max %d ns overall", base, slices.Max(late), slices.Max(us))

			cal, _ := cs.At(clk.host(52_500_000_000))
			err := clk.step(cal, 52_500_000_000, 20_000, -40_000).Validate()
			if !errors.Is(err, iket.ErrCausalStitchViolation) || !strings.Contains(err.Error(), "exceeds host step end") {
				t.Fatalf("40 us violation: Validate = %v, want ErrCausalStitchViolation exceeding host step end", err)
			}
		})
	}
}

// TestClockSessionRawFitError checks that the device-rate budget covers the
// error in the fitted device-to-raw rate. Each anchor's device read sits at
// an edge of its bracket, alternating, which tilts the fit as far as the
// bracket allows, and steps leave only 1 us between host and device.
func TestClockSessionRawFitError(t *testing.T) {
	clk := gb10Clock(true)
	clk.edgeRead = true
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	runSessionLags(t, clk, cs, 1_000, 1_000)
}

// TestClockSessionRawNTPJump checks that an NTP frequency update between
// calibrations, which the slew from the previous anchors cannot predict, is
// measured at the step and widens the bound to cover it.
func TestClockSessionRawNTPJump(t *testing.T) {
	clk := gb10Clock(true)
	clk.jumpAt, clk.jumpPPM = 61_000_000_000, 70
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	runSession(t, clk, cs) // last calibration at 60 s
	for _, end := range []int64{64_500_000_000, 64_900_000_000} {
		cal, _ := cs.At(clk.host(end))
		if err := clk.step(cal, end, 20_000, 10_000).Validate(); err != nil {
			t.Fatalf("step at %.1f s after the jump: Validate: %v", float64(end)/1e9, err)
		}
		err := clk.step(cal, end, -300_000, 10_000).Validate()
		if !errors.Is(err, iket.ErrCausalStitchViolation) || !strings.Contains(err.Error(), "precedes host launch") {
			t.Fatalf("300 us launch violation at %.1f s: Validate = %v, want ErrCausalStitchViolation", float64(end)/1e9, err)
		}
	}
}

// TestClockTimelineRawShortSpanUnfitted checks that raw anchors 0.45 s apart
// do not fit RawScale.
func TestClockTimelineRawShortSpanUnfitted(t *testing.T) {
	clk := gb10Clock(true)
	tl, err := iket.NewClockTimeline([]iket.ClockCalibration{clk.calibrate(t, 0), clk.calibrate(t, 450_000_000)}, iket.CalibrationConfig{})
	if err != nil {
		t.Fatalf("NewClockTimeline: %v", err)
	}
	if tl.RawScale != 0 || tl.RawDriftBoundPPM != 0 {
		t.Fatalf("RawScale=%v RawDriftBoundPPM=%v, want unfitted", tl.RawScale, tl.RawDriftBoundPPM)
	}
}

func TestReadHostInstant(t *testing.T) {
	m0, err := iket.MonotonicNanos()
	if err != nil {
		t.Skipf("MonotonicNanos: %v", err)
	}
	h, err := iket.ReadHostInstant()
	if err != nil {
		t.Fatalf("ReadHostInstant: %v", err)
	}
	if h.MonoNs < m0 || h.RawNs == 0 || h.ErrNs > h.MonoNs-m0 {
		t.Fatalf("ReadHostInstant = %+v after monotonic %d, want MonoNs >= %d, RawNs > 0, ErrNs <= %d", h, m0, m0, h.MonoNs-m0)
	}
}

func BenchmarkReadHostInstant(b *testing.B) {
	for b.Loop() {
		if _, err := iket.ReadHostInstant(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMonotonicNanos(b *testing.B) {
	for b.Loop() {
		if _, err := iket.MonotonicNanos(); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkClockSessionAdd measures the host work of one recalibration
// besides the device round trips: fitting 32 samples and refitting a full
// session's timeline.
func BenchmarkClockSessionAdd(b *testing.B) {
	clk := gb10Clock(true)
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	for i := range iket.DefaultMaxSessionCalibrations {
		cal, err := iket.CalibrateFromSamples(clk.samples(int64(i)*5_000_000_000), iket.CalibrationConfig{TimerTickNs: 32})
		if err != nil {
			b.Fatal(err)
		}
		if err := cs.Add(cal); err != nil {
			b.Fatal(err)
		}
	}
	samples := clk.samples(int64(iket.DefaultMaxSessionCalibrations) * 5_000_000_000)
	for b.Loop() {
		cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 32})
		if err != nil {
			b.Fatal(err)
		}
		if err := cs.Add(cal); err != nil {
			b.Fatal(err)
		}
	}
}

// TestHostClockSlew150ppm checks a slew beyond the 100 ppm budget, as just
// after an NTP step (-107 ppm was measured on the GB10). With raw readings
// the slew is measured at each step and only the device oscillator is
// budgeted, so every step passes, before and after the first rate fit, and
// a 40 us violation late in the session is still refused. With the budget
// alone the same steps fail.
func TestHostClockSlew150ppm(t *testing.T) {
	clk := gb10Clock(true)
	clk.ppm, clk.decayPPM = -150, 0
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	us := runSession(t, clk, cs)
	if m := slices.Max(us[len(us)/2:]); m > 12_000 {
		t.Fatalf("max uncertainty over the last 31 s %d ns, want <= 12000 ns", m)
	}
	cal, _ := cs.At(clk.host(52_500_000_000))
	err := clk.step(cal, 52_500_000_000, 20_000, -40_000).Validate()
	if !errors.Is(err, iket.ErrCausalStitchViolation) {
		t.Fatalf("40 us violation: Validate = %v, want ErrCausalStitchViolation", err)
	}

	// The same clock without raw readings: one calibration, a step 0.5 s
	// later. The scale=1 mapping is 75 us ahead; the budget allows 53 us.
	budget := clk
	budget.raw = false
	err = budget.step(budget.calibrate(t, 0), 500_000_000, 20_000, 10_000).Validate()
	if !errors.Is(err, iket.ErrCausalStitchViolation) || !strings.Contains(err.Error(), "exceeds host step end") {
		t.Fatalf("budget only: Validate = %v, want ErrCausalStitchViolation exceeding host step end", err)
	}
	// With raw readings the same single calibration passes.
	if err := clk.step(clk.calibrate(t, 0), 500_000_000, 20_000, 10_000).Validate(); err != nil {
		t.Fatalf("raw, one calibration: Validate: %v", err)
	}
}
