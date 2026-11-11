package iket_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func ExampleMeasureClockCalibration() {
	const trueOffsetNs int64 = 1_000_000_000
	rtts := []uint64{1800, 1400, 1200, 1600}
	idx := 0
	cal, err := iket.MeasureClockCalibration(iket.CalibrationConfig{
		Samples:     len(rtts),
		TimerTickNs: 1,
	}, func() (iket.ClockSample, error) {
		rtt := rtts[idx]
		devTick := uint64(500_000 + idx*10_000)
		idx++
		midHost := uint64(int64(devTick) + trueOffsetNs)
		return iket.ClockSample{
			HostBeforeNs: midHost - rtt/2,
			DeviceTick:   devTick,
			HostAfterNs:  midHost + rtt/2,
		}, nil
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("offset_ns=%d uncertainty_ns=%d min_rtt_ns=%d scale=%.1f\n",
		cal.OffsetNs, cal.UncertaintyNs, cal.MinRoundTripNs, cal.Scale)
	// Output:
	// offset_ns=1000000000 uncertainty_ns=604 min_rtt_ns=1200 scale=1.0
}

func ExampleClockCalibration_UncertaintyAtNs() {
	cal := iket.ClockCalibration{
		HostBaseNs:    10_000_000_000,
		UncertaintyNs: 3_300,
		Scale:         1.0,
		DriftBoundPPM: 100,
	}
	// 0.5 s after calibration, 100 ppm of drift adds 50 us.
	fmt.Println(cal.UncertaintyAtNs(10_000_000_000), cal.UncertaintyAtNs(10_500_000_000))
	// Output:
	// 3300 53300
}

func ExampleNewClockTimeline() {
	// Two calibrations 4 s apart; the host clock ran 90 ppm slow.
	cals := []iket.ClockCalibration{
		{HostBaseNs: 10_000_000_000, DeviceBaseNs: 1_000_000_000, UncertaintyNs: 3_300, Scale: 1},
		{HostBaseNs: 13_999_640_000, DeviceBaseNs: 5_000_000_000, UncertaintyNs: 3_300, Scale: 1},
	}
	tl, err := iket.NewClockTimeline(cals, iket.CalibrationConfig{})
	if err != nil {
		panic(err)
	}
	cal := tl.At(14_500_000_000)
	fmt.Printf("drift_ppm=%.1f anchor=%d uncertainty_ns=%d\n", tl.FittedDriftPPM, cal.HostBaseNs, cal.UncertaintyAtNs(14_500_000_000))
	// Output:
	// drift_ppm=-90.0 anchor=13999640000 uncertainty_ns=53336
}

func ExampleClockSession() {
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	cal := iket.ClockCalibration{HostBaseNs: 10_000_000_000, DeviceBaseNs: 1_000_000_000, UncertaintyNs: 3_300, Scale: 1}
	fmt.Println(cs.Due(10_000_000_000))
	if err := cs.Add(cal); err != nil {
		panic(err)
	}
	// The second calibration is due after the 2 s fit span, later ones
	// every 5 s.
	fmt.Println(cs.Due(11_000_000_000), cs.Due(12_000_000_000))
	// Output:
	// true
	// false true
}

func ExampleClockCalibration_ResolveHostToDeviceGap() {
	cal := iket.ClockCalibration{
		OffsetNs:      1_000_000_000,
		UncertaintyNs: 1000,
		Scale:         1.0,
	}
	shortGap := cal.ResolveHostToDeviceGap(10_000_000, 10_000_450)
	resolvedGap := cal.ResolveHostToDeviceGap(10_000_000, 10_002_500)
	fmt.Printf("short_unresolved=%v short_ns=%d resolved_unresolved=%v resolved_ns=%d\n",
		shortGap.Unresolved, shortGap.DurationNs, resolvedGap.Unresolved, resolvedGap.DurationNs)
	// Output:
	// short_unresolved=true short_ns=0 resolved_unresolved=false resolved_ns=2500
}

func TestCalibrateFromSamplesAndLinearFit(t *testing.T) {
	t.Run("short_span_min_rtt_and_uncertainty", func(t *testing.T) {
		const trueOffsetNs int64 = 2_500_000_000_000
		samples := make([]iket.ClockSample, 32)
		for i := range samples {
			devTick := uint64(10_000_000 + i*50_000) // 1.6 ms total span (< 2 s)
			rtt := uint64(2000 + (i%7)*300)
			if i == 19 {
				rtt = 1000 // minimum RTT = 1000 ns -> half RTT = 500 ns + 32 ns tick = 532 ns
			}
			midHost := uint64(int64(devTick) + trueOffsetNs)
			samples[i] = iket.ClockSample{
				HostBeforeNs: midHost - rtt/2,
				DeviceTick:   devTick,
				HostAfterNs:  midHost + rtt/2,
			}
		}
		cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 32})
		if err != nil {
			t.Fatalf("CalibrateFromSamples: %v", err)
		}
		if cal.OffsetNs != trueOffsetNs {
			t.Fatalf("OffsetNs = %d, want %d", cal.OffsetNs, trueOffsetNs)
		}
		if cal.MinRoundTripNs != 1000 {
			t.Fatalf("MinRoundTripNs = %d, want 1000", cal.MinRoundTripNs)
		}
		// Short span (< 2s): Scale is 1.0 and 1.6 ms * 100 ppm = 160 ns drift bound folded into uncertainty:
		// 500 (half RTT) + 32 (1 tick) + 160 (drift bound) = 691 or 692 ns.
		if cal.Scale != 1.0 {
			t.Fatalf("Scale = %v, want 1.0", cal.Scale)
		}
		if cal.UncertaintyNs < 532 || cal.UncertaintyNs > 700 {
			t.Fatalf("UncertaintyNs = %d, want in [532, 700]", cal.UncertaintyNs)
		}
	})

	t.Run("window_32ms_must_come_back_unfitted", func(t *testing.T) {
		// 32 samples spaced 1 ms apart (~31 ms window < DefaultMinFitSpanNs = 2 s)
		// must come back unfitted even if the caller passes a small MinFitSpanNs.
		const (
			baseHostNs uint64 = 5_000_000_000_000
			baseDevNs  uint64 = 1_000_000_000_000
		)
		samples := make([]iket.ClockSample, 32)
		for i := range samples {
			dtDev := uint64(i) * 1_000_000 // 1 ms step -> 31 ms total span
			devTick := baseDevNs + dtDev
			midHost := baseHostNs + uint64(math.Round(float64(dtDev)*1.000300))
			rtt := uint64(5800)
			samples[i] = iket.ClockSample{
				HostBeforeNs: midHost - rtt/2,
				DeviceTick:   devTick,
				HostAfterNs:  midHost + rtt/2,
			}
		}
		cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{
			TimerTickNs:  32,
			MinFitSpanNs: 10_000_000, // clamped up to DefaultMinFitSpanNs (2 s)
		})
		if err != nil {
			t.Fatalf("CalibrateFromSamples(32ms): %v", err)
		}
		if cal.DriftFitted {
			t.Fatalf("32ms window DriftFitted = true, want false (span=%d ns < 2s)", cal.SpanNs)
		}
		if !cal.DriftUnresolved {
			t.Fatalf("32ms window DriftUnresolved = false, want true")
		}
		if cal.Scale != 1.0 {
			t.Fatalf("32ms window Scale = %v, want 1.0 (unfitted)", cal.Scale)
		}
	})

	t.Run("long_span_2s_confidence_interval_contains_zero_unresolved", func(t *testing.T) {
		// 16 samples spanning 3.0 s with a 0.1 ppm apparent slope inside the
		// +/-0.4 ppm endpoint uncertainty interval must be marked DriftUnresolved=true
		// with Scale=1.0.
		const (
			baseHostNs uint64  = 5_000_000_000_000
			baseDevNs  uint64  = 1_000_000_000_000
			trueScale  float64 = 1.0000001 // +0.1 ppm
		)
		samples := make([]iket.ClockSample, 16)
		for i := range samples {
			dtDev := uint64(i) * 200_000_000 // 200 ms step -> 3.0 s total span
			devTick := baseDevNs + dtDev
			midHost := baseHostNs + uint64(math.Round(float64(dtDev)*trueScale))
			rtt := uint64(1200) // baseUncertainty = 601 ns -> 2*601e6 / 3e9 = 0.4007 ppm
			samples[i] = iket.ClockSample{
				HostBeforeNs: midHost - rtt/2,
				DeviceTick:   devTick,
				HostAfterNs:  midHost + rtt/2,
			}
		}
		cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 1})
		if err != nil {
			t.Fatalf("CalibrateFromSamples(long_span_sub_ci): %v", err)
		}
		if !cal.DriftFitted {
			t.Fatalf("DriftFitted = false, want true")
		}
		if !cal.DriftUnresolved {
			t.Fatalf("DriftUnresolved = false, want true (|%.3f ppm| <= %.3f ppm)", cal.FittedDriftPPM, cal.DriftUncertaintyPPM)
		}
		if cal.Scale != 1.0 {
			t.Fatalf("Scale = %.8f, want 1.0 when CI contains 0", cal.Scale)
		}
	})

	t.Run("long_span_linear_fit_scale", func(t *testing.T) {
		// Simulate 16 samples spanning 3.0 seconds with a 50 ppm clock rate difference (scale = 1.00005).
		const (
			baseHostNs uint64  = 5_000_000_000_000
			baseDevNs  uint64  = 1_000_000_000_000
			trueScale  float64 = 1.00005
		)
		samples := make([]iket.ClockSample, 16)
		for i := range samples {
			dtDev := uint64(i) * 200_000_000 // 200 ms step -> 3.0 s total span
			devTick := baseDevNs + dtDev
			midHost := baseHostNs + uint64(math.Round(float64(dtDev)*trueScale))
			rtt := uint64(1200)
			samples[i] = iket.ClockSample{
				HostBeforeNs: midHost - rtt/2,
				DeviceTick:   devTick,
				HostAfterNs:  midHost + rtt/2,
			}
		}
		cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 1})
		if err != nil {
			t.Fatalf("CalibrateFromSamples(long_span): %v", err)
		}
		if !cal.DriftFitted || cal.DriftUnresolved {
			t.Fatalf("DriftFitted=%v DriftUnresolved=%v, want true and false", cal.DriftFitted, cal.DriftUnresolved)
		}
		if math.Abs(cal.Scale-trueScale) > 1e-6 {
			t.Fatalf("Scale = %.8f, want %.8f (±1e-6)", cal.Scale, trueScale)
		}
		if cal.UncertaintyNs != 601 {
			t.Fatalf("UncertaintyNs = %d, want 601 (600 half-RTT + 1 tick)", cal.UncertaintyNs)
		}
	})
}

func TestPositiveControlSleepBracketRecovery(t *testing.T) {
	// Positive control: known host sleep (1.25 ms) between two device timestamp kernels
	// is recovered within uncertainty_ns.
	const (
		trueOffsetNs int64  = 900_000_000_000
		minRTTNs     uint64 = 1600 // half RTT = 800 ns + 1 ns tick = 801 ns uncertainty
	)
	var samples []iket.ClockSample
	for i := range 16 {
		devTick := uint64(200_000_000 + i*10_000)
		rtt := uint64(2200)
		if i == 5 {
			rtt = minRTTNs
		}
		midHost := uint64(int64(devTick) + trueOffsetNs)
		samples = append(samples, iket.ClockSample{
			HostBeforeNs: midHost - rtt/2,
			DeviceTick:   devTick,
			HostAfterNs:  midHost + rtt/2,
		})
	}
	cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 1})
	if err != nil {
		t.Fatalf("CalibrateFromSamples: %v", err)
	}
	if cal.UncertaintyNs != 816 {
		t.Fatalf("UncertaintyNs = %d, want 816 (800 half-RTT + 1 tick + 15 drift)", cal.UncertaintyNs)
	}

	const (
		hostSleepStartNs uint64 = 900_500_000_000
		hostSleepEndNs   uint64 = 900_501_250_000 // 1,250,000 ns (1.25 ms) sleep
	)
	// First timestamp kernel executes 300 ns before hostSleepStartNs;
	// second timestamp kernel executes 350 ns after hostSleepEndNs.
	// Total extra gap = 650 ns <= 2 * 801 ns = 1602 ns.
	devTickBefore := uint64(int64(hostSleepStartNs-300) - trueOffsetNs)
	devTickAfter := uint64(int64(hostSleepEndNs+350) - trueOffsetNs)

	res, err := cal.VerifySleepBracket(hostSleepStartNs, hostSleepEndNs, devTickBefore, devTickAfter)
	if err != nil {
		t.Fatalf("VerifySleepBracket failed: %v", err)
	}
	if res.HostSleepNs != 1_250_000 {
		t.Fatalf("HostSleepNs = %d, want 1250000", res.HostSleepNs)
	}
	if res.ResidualNs != 650 {
		t.Fatalf("ResidualNs = %d, want 650", res.ResidualNs)
	}
}

func TestMutantOffsetPerturbation10MicrosFailsStitch(t *testing.T) {
	// Mutant test required by Lane 48: perturb offset_ns by 10 us (±10,000 ns)
	// and verify the stitch test fails because a host span appears to end after
	// the kernel it launched starts, or vice versa.
	const trueOffsetNs int64 = 400_000_000_000
	cal := iket.ClockCalibration{
		HostBaseNs:     400_100_000_000,
		DeviceBaseNs:   100_000_000,
		OffsetNs:       trueOffsetNs,
		UncertaintyNs:  750,
		TimerTickNs:    1,
		MinRoundTripNs: 1498,
		Samples:        32,
		Scale:          1.0,
	}

	const (
		hostStartNs     uint64 = 400_200_000_000
		hostLaunchEndNs uint64 = 400_200_002_000
		hostEndNs       uint64 = 400_200_009_000
		devKernelStart  uint64 = 200_002_500 // maps to 400_200_002_500 (500 ns after launch end, 2500 ns after step start)
		devKernelEnd    uint64 = 200_007_500 // maps to 400_200_007_500 (1500 ns before host sync end)
		devStageStart   uint64 = 200_002_600
		devStageEnd     uint64 = 200_007_400
	)

	makeStitch := func(c iket.ClockCalibration) *iket.CausalStepStitch {
		return &iket.CausalStepStitch{
			WaveID:          1,
			RequestIDs:      []string{"req-alpha", "req-beta"},
			StepExternalID:  101,
			HostStartNs:     hostStartNs,
			HostLaunchEndNs: hostLaunchEndNs,
			HostEndNs:       hostEndNs,
			Calibration:     c,
			Kernels: []iket.StitchedKernel{
				{
					Name:          "ServeAttention4",
					Op:            "decode_attention",
					ExternalID:    101,
					DeviceStartNs: c.MapTimestamp(devKernelStart),
					DeviceEndNs:   c.MapTimestamp(devKernelEnd),
					StageCount:    3,
					MinStageStart: c.MapTimestamp(devStageStart),
					MaxStageEnd:   c.MapTimestamp(devStageEnd),
				},
			},
		}
	}

	// Unperturbed calibration must pass validation.
	unperturbed := makeStitch(cal)
	if err := unperturbed.Validate(); err != nil {
		t.Fatalf("unperturbed CausalStepStitch.Validate failed: %v", err)
	}
	if unperturbed.ExternalCorrelationCoverage != 1.0 {
		t.Fatalf("ExternalCorrelationCoverage = %v, want 1.0", unperturbed.ExternalCorrelationCoverage)
	}

	// Perturb offset_ns by -10 us (-10,000 ns): kernel appears to start at hostStartNs - 7,500 ns,
	// before the host step even started launching it.
	negPerturbed := cal.WithOffsetPerturbation(-10_000)
	if err := makeStitch(negPerturbed).Validate(); !errors.Is(err, iket.ErrCausalStitchViolation) {
		t.Fatalf("Validate with -10us offset perturbation = %v, want ErrCausalStitchViolation", err)
	}

	// Perturb offset_ns by +10 us (+10,000 ns): kernel appears to end at hostStartNs + 17,500 ns,
	// 8.5 us after host stream.Synchronize returned.
	posPerturbed := cal.WithOffsetPerturbation(+10_000)
	if err := makeStitch(posPerturbed).Validate(); !errors.Is(err, iket.ErrCausalStitchViolation) {
		t.Fatalf("Validate with +10us offset perturbation = %v, want ErrCausalStitchViolation", err)
	}
}

func TestUnresolvedHostDeviceGap(t *testing.T) {
	cal := iket.ClockCalibration{
		OffsetNs:      1_000_000_000,
		UncertaintyNs: 2_000, // 2 us uncertainty
		Scale:         1.0,
	}

	// Gap of 850 ns (< 2,000 ns uncertainty) must be unresolved and must NOT emit a numeric *_ns attribute.
	unresolved := cal.ResolveHostToDeviceGap(5_000_000, 5_000_850)
	if !unresolved.Unresolved {
		t.Fatal("expected 850 ns gap (< 2000 ns uncertainty) to be marked Unresolved")
	}
	if unresolved.DurationNs != 0 {
		t.Fatalf("unresolved DurationNs = %d, want 0", unresolved.DurationNs)
	}
	if v, err := unresolved.Value(); !errors.Is(err, iket.ErrUnresolvedGap) || v != 0 {
		t.Fatalf("unresolved Value() = (%d, %v), want (0, ErrUnresolvedGap)", v, err)
	}
	attrs := make(map[string]any)
	unresolved.ApplyAttrs(attrs, "launch_latency")
	if attrs["launch_latency_unresolved"] != true {
		t.Fatalf("attrs[launch_latency_unresolved] = %v, want true", attrs["launch_latency_unresolved"])
	}
	if _, exists := attrs["launch_latency_ns"]; exists {
		t.Fatalf("attrs[launch_latency_ns] must be omitted when unresolved, got %v", attrs["launch_latency_ns"])
	}

	// Gap of 3,500 ns (>= 2,000 ns uncertainty) is resolved and emits launch_latency_ns.
	resolved := cal.ResolveHostToDeviceGap(5_000_000, 5_003_500)
	if resolved.Unresolved || resolved.DurationNs != 3_500 {
		t.Fatalf("resolved gap = %+v, want Unresolved=false DurationNs=3500", resolved)
	}
	attrs2 := make(map[string]any)
	resolved.ApplyAttrs(attrs2, "launch_latency")
	if attrs2["launch_latency_unresolved"] != false || attrs2["launch_latency_ns"] != int64(3_500) {
		t.Fatalf("resolved attrs = %v, want unresolved=false and launch_latency_ns=3500", attrs2)
	}
}

func TestCausalStepStitchCoverageAndValidation(t *testing.T) {
	cal := iket.ClockCalibration{
		OffsetNs:      1_000_000,
		UncertaintyNs: 500,
		Scale:         1.0,
	}
	stitch := &iket.CausalStepStitch{
		WaveID:          3,
		RequestIDs:      []string{"req-1"},
		StepExternalID:  99,
		HostStartNs:     10_000_000,
		HostLaunchEndNs: 10_001_000,
		HostEndNs:       10_020_000,
		Calibration:     cal,
		Kernels: []iket.StitchedKernel{
			{
				Name:          "ServeEmbed",
				Op:            "embed",
				ExternalID:    99,
				DeviceStartNs: 10_001_200,
				DeviceEndNs:   10_005_000,
			},
			{
				Name:          "ServeRMSNorm",
				Op:            "input_norm",
				ExternalID:    0, // unattributed!
				DeviceStartNs: 10_005_500,
				DeviceEndNs:   10_009_000,
			},
		},
	}
	if err := stitch.Validate(); err != nil {
		t.Fatalf("stitch.Validate: %v", err)
	}
	if stitch.ExternalCorrelationCoverage != 0.5 {
		t.Fatalf("ExternalCorrelationCoverage = %v, want 0.5", stitch.ExternalCorrelationCoverage)
	}
	if len(stitch.UnmatchedKernels) != 1 || stitch.UnmatchedKernels[0] != "ServeRMSNorm" {
		t.Fatalf("UnmatchedKernels = %v, want [ServeRMSNorm]", stitch.UnmatchedKernels)
	}
	// HostToDeviceGap is 10_001_200 - 10_000_000 = 1,200 ns >= 500 ns -> resolved.
	if stitch.HostToDeviceGap.Unresolved || stitch.HostToDeviceGap.DurationNs != 1200 {
		t.Fatalf("HostToDeviceGap = %+v, want resolved 1200 ns", stitch.HostToDeviceGap)
	}
}

func TestNativeClockCalibrationSleepBracketAndStitch(t *testing.T) {
	if os.Getenv("CUDAPROFILE_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: CUDAPROFILE_NATIVE_TEST=1 required")
	}
	if os.Getenv("CUDAPROFILE_SKIP_CUDALOCK") != "1" {
		if _, err := cudalock.Inherited(os.Getenv); err != nil {
			t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
		}
	}
	cudatest.NVCC(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()
	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("device=%q arch=sm_%d%d", devName, maj, minCC)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	const src = `
extern "C" __global__ void iket_globaltimer_stamp(unsigned long long* out, int slot) {
	if (threadIdx.x == 0 && blockIdx.x == 0) {
		unsigned long long gt = 0;
		asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
		out[slot] = gt;
	}
}

extern "C" __global__ void iket_globaltimer_sample_ticks(unsigned long long* out, int count) {
	if (threadIdx.x == 0 && blockIdx.x == 0) {
		for (int i = 0; i < count; i++) {
			unsigned long long c0 = clock64();
			unsigned long long wait = (unsigned long long)((i & 7) * 8);
			while (clock64() - c0 < wait) {
			}
			unsigned long long gt = 0;
			asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
			out[i] = gt;
		}
	}
}
`
	cm := compileNativeModule(t, ctx, dev, "iket_globaltimer_stamp.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_globaltimer_stamp")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}
	fnTicks, err := mod.Function("iket_globaltimer_sample_ticks")
	if err != nil {
		t.Fatalf("Function(iket_globaltimer_sample_ticks): %v", err)
	}

	const tickSampleCount = 4096
	dTicks, err := cudamem.Alloc[uint64](dev, tickSampleCount)
	if err != nil {
		t.Fatalf("Alloc[uint64](%d): %v", tickSampleCount, err)
	}
	defer func() { _ = dTicks.Free() }()
	hostTicks := make([]uint64, tickSampleCount)

	dStamps, err := cudamem.Alloc[uint64](dev, 2)
	if err != nil {
		t.Fatalf("Alloc[uint64](2): %v", err)
	}
	defer func() { _ = dStamps.Free() }()

	hostStamps := make([]uint64, 2)
	launchAndSync := func(slot int32) error {
		pOut := uint64(dStamps.Ptr())
		s := slot
		args := []unsafe.Pointer{
			unsafe.Pointer(&pOut),
			unsafe.Pointer(&s),
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			if err := fn.Launch([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, raw, args); err != nil {
				return err
			}
			return raw.Synchronize()
		}); err != nil {
			return err
		}
		return nil
	}
	readStamps := func() (uint64, uint64, error) {
		if err := dStamps.CopyToHost(hostStamps); err != nil {
			return 0, 0, err
		}
		return hostStamps[0], hostStamps[1], nil
	}

	var cal, driftCal iket.ClockCalibration
	var liveStepStitch *iket.CausalStepStitch
	var stepDevTick uint64
	var measuredTickNs uint64
	err = dev.WithContext(func() error {
		// Measure per-device %globaltimer tick resolution (32 ns on GB10, 1024 ns on L4).
		pTicks := uint64(dTicks.Ptr())
		cntArg := int32(tickSampleCount)
		tickArgs := []unsafe.Pointer{
			unsafe.Pointer(&pTicks),
			unsafe.Pointer(&cntArg),
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			if err := fnTicks.Launch([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, tickArgs); err != nil {
				return err
			}
			return raw.Synchronize()
		}); err != nil {
			return err
		}
		if err := dTicks.CopyToHost(hostTicks); err != nil {
			return err
		}
		measuredTickNs = iket.ResolveTickQuantumFromTimestamps(hostTicks)
		if measuredTickNs == 0 {
			measuredTickNs = iket.DefaultGlobalTimerToleranceNs
		}

		// Warmup kernel launch before K-sample calibration.
		for i := 0; i < 4; i++ {
			if err := launchAndSync(0); err != nil {
				return err
			}
		}
		var err error
		cal, err = iket.MeasureClockCalibration(
			iket.CalibrationConfig{Samples: 32, TimerTickNs: measuredTickNs},
			func() (iket.ClockSample, error) {
				h0, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h1, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				t0, _, err := readStamps()
				if err != nil {
					return iket.ClockSample{}, err
				}
				return iket.ClockSample{
					HostStartNs: h0,
					DeviceTick:  t0,
					HostEndNs:   h1,
				}, nil
			},
		)
		if err != nil {
			return err
		}

		// Second 32-sample pass spaced over ~32ms (< DefaultMinFitSpanNs = 2s):
		// verify that a 32ms window comes back unfitted (DriftFitted=false, DriftUnresolved=true, Scale=1.0).
		unfitted32msCal, err := iket.MeasureClockCalibration(
			iket.CalibrationConfig{Samples: 32, TimerTickNs: measuredTickNs, MinFitSpanNs: 10_000_000},
			func() (iket.ClockSample, error) {
				time.Sleep(1 * time.Millisecond)
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h0, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h1, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				t0, _, err := readStamps()
				if err != nil {
					return iket.ClockSample{}, err
				}
				return iket.ClockSample{
					HostStartNs: h0,
					DeviceTick:  t0,
					HostEndNs:   h1,
				}, nil
			},
		)
		if err != nil {
			return err
		}
		if unfitted32msCal.DriftFitted || !unfitted32msCal.DriftUnresolved || unfitted32msCal.Scale != 1.0 {
			return fmt.Errorf("32ms window must come back unfitted: got DriftFitted=%v DriftUnresolved=%v Scale=%v",
				unfitted32msCal.DriftFitted, unfitted32msCal.DriftUnresolved, unfitted32msCal.Scale)
		}

		// Third 32-sample pass spaced over ~2.2s (>= DefaultMinFitSpanNs = 2s)
		// to measure live host CLOCK_MONOTONIC <-> GPU %globaltimer slope with its confidence interval.
		driftCal, err = iket.MeasureClockCalibration(
			iket.CalibrationConfig{Samples: 32, TimerTickNs: measuredTickNs},
			func() (iket.ClockSample, error) {
				time.Sleep(70 * time.Millisecond)
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h0, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h1, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				t0, _, err := readStamps()
				if err != nil {
					return iket.ClockSample{}, err
				}
				return iket.ClockSample{
					HostStartNs: h0,
					DeviceTick:  t0,
					HostEndNs:   h1,
				}, nil
			},
		)
		if err != nil {
			return err
		}

		// Re-run burst calibration immediately before liveStepStitch and sleep
		// brackets so the burst offset is fresh (not 2.2s old).
		cal, err = iket.MeasureClockCalibration(
			iket.CalibrationConfig{Samples: 32, TimerTickNs: measuredTickNs},
			func() (iket.ClockSample, error) {
				h0, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				if err := launchAndSync(0); err != nil {
					return iket.ClockSample{}, err
				}
				h1, err := iket.MonotonicNanos()
				if err != nil {
					return iket.ClockSample{}, err
				}
				t0, _, err := readStamps()
				if err != nil {
					return iket.ClockSample{}, err
				}
				return iket.ClockSample{
					HostStartNs: h0,
					DeviceTick:  t0,
					HostEndNs:   h1,
				}, nil
			},
		)
		if err != nil {
			return err
		}

		// Live causal step stitch bracket: host launch [stepH0..stepLaunchEnd] -> GPU %globaltimer -> host sync stepH1.
		var stepH0, stepLaunchEnd, stepH1 uint64
		pOut := uint64(dStamps.Ptr())
		s0 := int32(0)
		args0 := []unsafe.Pointer{
			unsafe.Pointer(&pOut),
			unsafe.Pointer(&s0),
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			var err error
			stepH0, err = iket.MonotonicNanos()
			if err != nil {
				return err
			}
			if err := fn.Launch([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, raw, args0); err != nil {
				return err
			}
			stepLaunchEnd, err = iket.MonotonicNanos()
			if err != nil {
				return err
			}
			if err := raw.Synchronize(); err != nil {
				return err
			}
			stepH1, err = iket.MonotonicNanos()
			return err
		}); err != nil {
			return err
		}
		devTick, _, err := readStamps()
		if err != nil {
			return err
		}
		stepDevTick = devTick
		calKernelTs := cal.MapTimestamp(devTick)
		kernelEndTs := calKernelTs + 100
		if stepH1 > calKernelTs+200 {
			kernelEndTs = stepH1 - 200
		}
		liveStepStitch = &iket.CausalStepStitch{
			WaveID:          1,
			RequestIDs:      []string{"live-req-1"},
			StepExternalID:  101,
			HostStartNs:     stepH0,
			HostLaunchEndNs: stepLaunchEnd,
			HostEndNs:       stepH1,
			Calibration:     cal,
			Kernels: []iket.StitchedKernel{
				{
					Name:          "iket_globaltimer_stamp",
					Op:            "stamp",
					ExternalID:    101,
					DeviceStartNs: calKernelTs,
					DeviceEndNs:   kernelEndTs,
					StageCount:    1,
					MinStageStart: calKernelTs + 10,
					MaxStageEnd:   kernelEndTs - 10,
				},
			},
		}
		return nil
	})
	if err != nil {
		t.Fatalf("MeasureClockCalibration: %v", err)
	}
	driftPpm := (driftCal.Scale - 1.0) * 1e6
	t.Logf("measured_calibration (burst): samples=%d offset_ns=%d uncertainty_ns=%d min_rtt_ns=%d timer_tick_ns=%d drift_fitted=%v drift_unresolved=%v",
		cal.Samples, cal.OffsetNs, cal.UncertaintyNs, cal.MinRoundTripNs, cal.TimerTickNs, cal.DriftFitted, cal.DriftUnresolved)
	t.Logf("measured_calibration (2.2s drift window): samples=%d span_ns=%d offset_ns=%d uncertainty_ns=%d min_rtt_ns=%d drift_fitted=%v fitted_scale=%.9f fitted_drift_ppm=%+.3f drift_uncertainty_ppm=±%.3f drift_unresolved=%v scale=%.9f effective_drift_ppm=%+.3f",
		driftCal.Samples, driftCal.SpanNs, driftCal.OffsetNs, driftCal.UncertaintyNs, driftCal.MinRoundTripNs,
		driftCal.DriftFitted, driftCal.FittedScale, driftCal.FittedDriftPPM, driftCal.DriftUncertaintyPPM, driftCal.DriftUnresolved, driftCal.Scale, driftPpm)

	if err := liveStepStitch.Validate(); err != nil {
		t.Fatalf("liveStepStitch.Validate: %v", err)
	}
	t.Logf("live_step_stitch: host_rtt_ns=%d coverage=%.2f host_to_dev_unresolved=%v dev_to_host_unresolved=%v",
		liveStepStitch.HostEndNs-liveStepStitch.HostStartNs,
		liveStepStitch.ExternalCorrelationCoverage,
		liveStepStitch.HostToDeviceGap.Unresolved,
		liveStepStitch.DeviceToHostGap.Unresolved)

	// Mutant check on live GPU step stitch: perturbing offset_ns by -10 us or +10 us must fail Validate().
	for _, deltaNs := range []int64{-10_000, +10_000} {
		mutStitch := *liveStepStitch
		mutCal := cal.WithOffsetPerturbation(deltaNs)
		mutStitch.Calibration = mutCal
		calTs := mutCal.MapTimestamp(stepDevTick)
		dur := liveStepStitch.Kernels[0].DeviceEndNs - liveStepStitch.Kernels[0].DeviceStartNs
		mutStitch.Kernels = []iket.StitchedKernel{
			{
				Name:          "iket_globaltimer_stamp",
				Op:            "stamp",
				ExternalID:    101,
				DeviceStartNs: calTs,
				DeviceEndNs:   calTs + dur,
				StageCount:    1,
				MinStageStart: calTs + 10,
				MaxStageEnd:   calTs + dur - 10,
			},
		}
		if err := mutStitch.Validate(); !errors.Is(err, iket.ErrCausalStitchViolation) {
			t.Fatalf("live mutStitch.Validate(delta=%d ns) = %v, want ErrCausalStitchViolation", deltaNs, err)
		}
	}

	for _, sleepDur := range []time.Duration{500 * time.Microsecond, 2 * time.Millisecond} {
		var devBefore, devAfter, hostBefore, hostAfter uint64
		err := dev.WithContext(func() error {
			if err := launchAndSync(0); err != nil {
				return err
			}
			var err error
			hostBefore, err = iket.MonotonicNanos()
			if err != nil {
				return err
			}
			time.Sleep(sleepDur)
			hostAfter, err = iket.MonotonicNanos()
			if err != nil {
				return err
			}
			if err := launchAndSync(1); err != nil {
				return err
			}
			devBefore, devAfter, err = readStamps()
			return err
		})
		if err != nil {
			t.Fatalf("sleep bracket (%v): %v", sleepDur, err)
		}
		res, err := cal.VerifySleepBracket(hostBefore, hostAfter, devBefore, devAfter)
		if err != nil {
			t.Fatalf("VerifySleepBracket(%v) failed: %v", sleepDur, err)
		}
		t.Logf("positive_control_sleep_bracket(%v): host_sleep_ns=%d device_span_ns=%d residual_ns=%d uncertainty_ns=%d",
			sleepDur, res.HostSleepNs, res.DeviceSpanNs, res.ResidualNs, res.UncertaintyNs)

		// Mutant: shift offset_ns by -(2*uncertainty_ns + 50_000) so the second kernel precedes hostAfter by > uncertainty_ns.
		perturbation := -(int64(2*cal.UncertaintyNs) + 50_000)
		perturbed := cal.WithOffsetPerturbation(perturbation)
		if _, err := perturbed.VerifySleepBracket(hostBefore, hostAfter, devBefore, devAfter); !errors.Is(err, iket.ErrCausalStitchViolation) {
			t.Fatalf("perturbed VerifySleepBracket(%v, delta=%d) = %v, want ErrCausalStitchViolation", sleepDur, perturbation, err)
		}
	}
}

func TestCalibrateTrace(t *testing.T) {
	tests := []struct {
		name    string
		cal     iket.ClockCalibration
		inTs    uint64
		wantTs  uint64
		wantErr bool
	}{
		{
			name:   "identity zero scale",
			cal:    iket.ClockCalibration{Rank: 0},
			inTs:   1500,
			wantTs: 1500,
		},
		{
			name: "affine offset and scale",
			cal: iket.ClockCalibration{
				Rank:         1,
				HostBaseNs:   10_000,
				DeviceBaseNs: 1_000,
				Scale:        1.5,
			},
			inTs:   1_200,
			wantTs: 10_300,
		},
		{
			name: "device before base without underflow",
			cal: iket.ClockCalibration{
				Rank:         0,
				HostBaseNs:   5_000,
				DeviceBaseNs: 2_000,
				Scale:        1.0,
			},
			inTs:   1_500,
			wantTs: 4_500,
		},
		{
			name: "device before base clamped to zero on underflow",
			cal: iket.ClockCalibration{
				Rank:         0,
				HostBaseNs:   100,
				DeviceBaseNs: 2_000,
				Scale:        1.0,
			},
			inTs:   500,
			wantTs: 0,
		},
		{
			name:    "negative rank error",
			cal:     iket.ClockCalibration{Rank: -1},
			wantErr: true,
		},
		{
			name:    "negative scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: -0.5},
			wantErr: true,
		},
		{
			name:    "nan scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: math.NaN()},
			wantErr: true,
		},
		{
			name:    "inf scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: math.Inf(1)},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cal.Validate()
			if tc.wantErr {
				if err == nil {
					t.Fatalf("Validate(%+v) = nil, want error", tc.cal)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate(%+v): %v", tc.cal, err)
			}
			got := tc.cal.MapTimestamp(tc.inTs)
			if got != tc.wantTs {
				t.Fatalf("MapTimestamp(%d) = %d, want %d", tc.inTs, got, tc.wantTs)
			}
		})
	}

	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1250, End: 1250, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(raw, "megakernel", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "dma_load",
		2: "doorbell",
	})
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	it.Launches[0].Ranges[0].InternalEvents = []iket.InternalEvent{
		{Timestamp: 1100, EventID: 1},
	}
	if err := it.AppendGraphSpanTrace(7, raw, "graph_node", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "dma_load",
		2: "doorbell",
	}); err != nil {
		t.Fatalf("AppendGraphSpanTrace: %v", err)
	}

	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   1_000_000,
		DeviceBaseNs: 1000,
		Scale:        2.0,
	}
	calibrated, err := iket.CalibrateTrace(it, cal)
	if err != nil {
		t.Fatalf("CalibrateTrace: %v", err)
	}
	// Ensure original trace was not mutated.
	if it.Launches[0].Ranges[0].StartTs != 1000 {
		t.Fatalf("original trace mutated: StartTs = %d", it.Launches[0].Ranges[0].StartTs)
	}
	gotRange := calibrated.Launches[0].Ranges[0]
	if gotRange.StartTs != 1_000_000 || gotRange.EndTs != 1_000_400 {
		t.Fatalf("calibrated range = [%d, %d], want [1000000, 1000400]", gotRange.StartTs, gotRange.EndTs)
	}
	gotMarker := calibrated.Launches[0].Markers[0]
	if gotMarker.Timestamp != 1_000_500 {
		t.Fatalf("calibrated marker timestamp = %d, want 1000500", gotMarker.Timestamp)
	}
	gotWL := calibrated.Launches[0].WarpLifetimes[0]
	if gotWL.StartTs != 1_000_000 || gotWL.EndTs != 1_000_500 {
		t.Fatalf("calibrated warpLifetime = [%d, %d], want [1000000, 1000500]", gotWL.StartTs, gotWL.EndTs)
	}
	gotIE := calibrated.Launches[0].Ranges[0].InternalEvents[0]
	if gotIE.Timestamp != 1_000_200 {
		t.Fatalf("calibrated internalEvent timestamp = %d, want 1000200", gotIE.Timestamp)
	}
	gotGraphRange := calibrated.GraphLaunches["graph_exec_7:0"][0].Ranges[0]
	if gotGraphRange.StartTs != 1_000_000 || gotGraphRange.EndTs != 1_000_400 {
		t.Fatalf("calibrated graph range = [%d, %d], want [1000000, 1000400]", gotGraphRange.StartTs, gotGraphRange.EndTs)
	}
}

func TestMergeMultiRankTraces(t *testing.T) {
	// Rank 0 device clock starts around 10_000, Rank 1 device clock has +50_000 skew.
	t0 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 10_100, End: 10_300, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	t1 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 60_350, End: 60_500, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	it0, err := iket.FromSpanTrace(t0, "gin_allreduce", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{1: "gin_put"})
	if err != nil {
		t.Fatalf("rank 0 FromSpanTrace: %v", err)
	}
	it1, err := iket.FromSpanTrace(t1, "gin_allreduce", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{1: "gin_wait"})
	if err != nil {
		t.Fatalf("rank 1 FromSpanTrace: %v", err)
	}

	merged, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{
			1: it1,
			0: it0,
		},
		map[int]iket.ClockCalibration{
			0: {Rank: 0, HostBaseNs: 1_000_000, DeviceBaseNs: 10_000, Scale: 1.0},
			1: {Rank: 1, HostBaseNs: 1_000_000, DeviceBaseNs: 60_000, Scale: 1.0},
		},
	)
	if err != nil {
		t.Fatalf("MergeMultiRankTraces: %v", err)
	}
	if err := merged.Validate(); err != nil {
		t.Fatalf("merged.Validate: %v", err)
	}
	if len(merged.Launches) != 2 {
		t.Fatalf("len(merged.Launches) = %d, want 2", len(merged.Launches))
	}
	r0 := merged.Launches[0].Ranges[0]
	r1 := merged.Launches[1].Ranges[0]
	if r0.StartTs != 1_000_100 || r0.EndTs != 1_000_300 {
		t.Fatalf("rank 0 calibrated range = [%d, %d], want [1000100, 1000300]", r0.StartTs, r0.EndTs)
	}
	if r1.StartTs != 1_000_350 || r1.EndTs != 1_000_500 {
		t.Fatalf("rank 1 calibrated range = [%d, %d], want [1000350, 1000500]", r1.StartTs, r1.EndTs)
	}
	// Regression test (P2): rank 0 at blockZ=1 and rank 1 at blockZ=0 must
	// merge to two distinct locations without BlockZ aliasing.
	z0 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 1, Warp: 0, ID: 1}, // grid [1,1,2] -> blockZ=1
		},
	}
	z1 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 0, Warp: 0, ID: 1}, // grid [1,1,2] -> blockZ=0
		},
	}
	iz0, err := iket.FromSpanTrace(z0, "grid3d", [3]int{1, 1, 2}, [3]int{128, 1, 1}, map[uint16]string{1: "op"})
	if err != nil {
		t.Fatal(err)
	}
	iz1, err := iket.FromSpanTrace(z1, "grid3d", [3]int{1, 1, 2}, [3]int{128, 1, 1}, map[uint16]string{1: "op"})
	if err != nil {
		t.Fatal(err)
	}
	merged3D, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{0: iz0, 1: iz1},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(merged3D.LocationTable) != 2 {
		t.Fatalf("len(merged3D.LocationTable) = %d, want 2 distinct locations (got %+v)", len(merged3D.LocationTable), merged3D.LocationTable)
	}
	if merged3D.LocationTable[0].Rank != 0 || merged3D.LocationTable[0].CTAID[2] != 1 {
		t.Fatalf("merged3D.LocationTable[0] = %+v, want Rank=0 CTAID[2]=1", merged3D.LocationTable[0])
	}
	if merged3D.LocationTable[1].Rank != 1 || merged3D.LocationTable[1].CTAID[2] != 0 {
		t.Fatalf("merged3D.LocationTable[1] = %+v, want Rank=1 CTAID[2]=0", merged3D.LocationTable[1])
	}
	loc0 := merged.LocationTable[r0.PrimaryLocIdx()]
	loc1 := merged.LocationTable[r1.PrimaryLocIdx()]
	if loc0.Rank != 0 || loc1.Rank != 1 {
		t.Fatalf("locations Rank = (%d, %d), want (0, 1)", loc0.Rank, loc1.Rank)
	}
	if loc0.CTAID[2] != 0 || loc1.CTAID[2] != 0 {
		t.Fatalf("locations CTAID[2] = (%d, %d), want (0, 0) unmodified", loc0.CTAID[2], loc1.CTAID[2])
	}
}

func TestWritePerfettoFlowJSON(t *testing.T) {
	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1450, End: 1450, SM: 0, Block: 0, Warp: 0, ID: 3},
			{Start: 1500, End: 1900, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(raw, "persistent_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "tma_load",
		2: "mma_compute",
		3: "barrier_arrive",
	})
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	it.Launches[0].Ranges[0].PayloadType = iket.PayloadI64
	it.Launches[0].Ranges[0].PayloadVal = iket.Int64Payload(42)

	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatalf("NewDAG: %v", err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "smem_ready", "mbarrier"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}

	var buf bytes.Buffer
	if err := iket.WritePerfettoFlowJSON(&buf, it, dag); err != nil {
		t.Fatalf("WritePerfettoFlowJSON: %v", err)
	}

	var doc struct {
		DisplayTimeUnit string `json:"displayTimeUnit"`
		TraceEvents     []struct {
			Ph   string         `json:"ph"`
			Bp   string         `json:"bp"`
			S    string         `json:"s"`
			Name string         `json:"name"`
			Cat  string         `json:"cat"`
			ID   uint64         `json:"id"`
			Args map[string]any `json:"args"`
		} `json:"traceEvents"`
	}
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatalf("json.Unmarshal Perfetto flow JSON: %v\nraw:\n%s", err, buf.String())
	}

	var countX, countI, countS, countF int
	var flowStartID, flowEndID uint64
	for _, ev := range doc.TraceEvents {
		switch ev.Ph {
		case "X":
			countX++
		case "i":
			if ev.S == "t" {
				countI++
			}
		case "s":
			if ev.Cat == "iket_flow" {
				countS++
				flowStartID = ev.ID
			}
		case "f":
			if ev.Cat == "iket_flow" && ev.Bp == "e" {
				countF++
				flowEndID = ev.ID
			}
		}
	}
	if countX != 2 {
		t.Fatalf("complete events (ph=X) = %d, want 2", countX)
	}
	if countI != 1 {
		t.Fatalf("instant events (ph=i,s=t) = %d, want 1", countI)
	}
	if countS != 1 || countF != 1 {
		t.Fatalf("flow events (ph=s: %d, ph=f: %d), want (1, 1)", countS, countF)
	}
	if flowStartID == 0 || flowStartID != flowEndID {
		t.Fatalf("flow IDs = (%d, %d), want matching non-zero ID", flowStartID, flowEndID)
	}
}

func ExampleCalibrateTrace() {
	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 2_000, End: 2_500, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	it, err := iket.FromSpanTrace(raw, "megakernel", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "prefetch",
	})
	if err != nil {
		panic(err)
	}
	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   100_000,
		DeviceBaseNs: 2_000,
		Scale:        1.0,
	}
	calibrated, err := iket.CalibrateTrace(it, cal)
	if err != nil {
		panic(err)
	}
	r := calibrated.Launches[0].Ranges[0]
	fmt.Printf("%s start=%d end=%d\n", calibrated.StringTable[r.RangeNameIdx], r.StartTs, r.EndTs)
	// Output:
	// prefetch start=100000 end=100500
}
