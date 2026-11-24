//go:build linux

package hotreload_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

const (
	scorerKernelName  = "scorer_saxpy"
	scorerBlockSize   = 256
	scorerBaseIters   = 1024
	scorerExtraIters  = 64 // ~6.25% extra dependent FP32 FMAs
	scorerABBABlocks  = 12 // 24 A + 24 B samples per shape
	scorerWarmupRuns  = 8
	scorerTablePeriod = 1024
	scorerAlpha       = float32(2.5)
)

const scorerBaselineSource = `extern "C" __global__ void scorer_saxpy(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    float a,
    int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = a * x[i] + y[i];
  #pragma unroll 1
  for (int k = 0; k < 1024; k++) {
    acc = fmaf(acc, 0.9999f, 0.0001f);
  }
  out[i] = acc;
}
`

// scorerSlowerSource computes bit-identical output to scorerBaselineSource
// while adding 64 dependent FP32 FMA instructions via inline PTX so ptxas
// cannot dead-code-eliminate the extra work (~4-6% slower on both sm_121 and sm_103).
const scorerSlowerSource = `extern "C" __global__ void scorer_saxpy(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    float a,
    int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = a * x[i] + y[i];
  #pragma unroll 1
  for (int k = 0; k < 1024; k++) {
    acc = fmaf(acc, 0.9999f, 0.0001f);
  }
  float extra = acc;
  float c1 = 0.9999f;
  float c2 = 0.0001f;
  #pragma unroll 1
  for (int k = 0; k < 64; k++) {
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(extra) : "f"(c1), "f"(c2));
  }
  if (extra == 1e30f) {
    acc = extra;
  }
  out[i] = acc;
}
`

const scorerBrokenParitySource = `extern "C" __global__ void scorer_saxpy(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    float a,
    int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = a * x[i] + y[i];
  #pragma unroll 1
  for (int k = 0; k < 1024; k++) {
    acc = fmaf(acc, 0.9999f, 0.0001f);
  }
  out[i] = acc + 1.0f;
}
`

type scorerNVML struct {
	available     bool
	driverVersion string
	dev           nvml.Device
	minClockMHz   uint32
	maxClockMHz   uint32
	maxPowerW     float64
	throttleHits  int
	samples       int
}

func openScorerNVML(t *testing.T) (*scorerNVML, func()) {
	t.Helper()
	s := &scorerNVML{}
	if err := nvml.Init(); err != nil {
		t.Logf("nvml: unavailable (%v); continuing with zero NVML telemetry", err)
		return s, func() {}
	}
	cleanup := func() { _ = nvml.Shutdown() }
	if v, err := nvml.SystemGetDriverVersion(); err == nil {
		s.driverVersion = v
	}
	dev, err := nvml.NewDeviceByIndex(0)
	if err != nil {
		t.Logf("nvml: device 0 unavailable (%v); continuing with zero NVML telemetry", err)
		cleanup()
		return s, func() {}
	}
	s.available = true
	s.dev = dev
	return s, cleanup
}

// benignClockEventMask excludes non-throttling NVML clock event states so
// ScoreABBA only rejects samples that experienced actual power, thermal, or
// hardware throttling.
const benignClockEventMask = nvml.ClocksEventReasonGpuIdle |
	nvml.ClocksEventReasonApplicationsClocksSetting |
	nvml.ClocksEventReasonDisplayClockSetting

func (s *scorerNVML) sample() (clockMHz uint32, powerW float64, throttleMask uint64) {
	if s == nil || !s.available {
		return 0, 0, 0
	}
	if clk, err := s.dev.ClockInfo(nvml.ClockSm); err == nil {
		clockMHz = clk
		if s.minClockMHz == 0 || clk < s.minClockMHz {
			s.minClockMHz = clk
		}
		if clk > s.maxClockMHz {
			s.maxClockMHz = clk
		}
	}
	if mw, err := s.dev.PowerUsage(); err == nil {
		powerW = float64(mw) / 1000.0
		if powerW > s.maxPowerW {
			s.maxPowerW = powerW
		}
	}
	mask, err := readScorerThrottleReasons(s.dev)
	if err == nil {
		throttleMask = mask &^ benignClockEventMask
		if throttleMask != 0 {
			s.throttleHits++
		}
	}
	s.samples++
	return clockMHz, powerW, throttleMask
}

func readScorerThrottleReasons(dev nvml.Device) (uint64, error) {
	mask, err := dev.CurrentClocksEventReasons()
	if err == nil || !nvml.IsUnsupported(err) {
		return mask, err
	}
	var legacy uint64
	if err2 := dev.CurrentClocksThrottleReasons(&legacy); err2 == nil {
		return legacy, nil
	}
	return 0, err
}

type scorerShape struct {
	name    string
	n       int
	heldOut bool
	x       cuda.Slice[float32]
	y       cuda.Slice[float32]
	out     cuda.Slice[float32]
	hout    []float32
	ref     []float32 // periodic reference table of length scorerTablePeriod
}

func newScorerShape(t *testing.T, dev *cuda.Device, name string, n int, heldOut bool) *scorerShape {
	t.Helper()
	tableX := make([]float32, scorerTablePeriod)
	tableY := make([]float32, scorerTablePeriod)
	ref := make([]float32, scorerTablePeriod)
	for p := range scorerTablePeriod {
		xv := float32(math.Sin(float64(p)*0.013 + 0.25))
		yv := float32(p%97) / 97.0
		tableX[p] = xv
		tableY[p] = yv
		ref[p] = expectedScorerElem(scorerAlpha, xv, yv)
	}
	hx := make([]float32, n)
	hy := make([]float32, n)
	for i := range n {
		p := i % scorerTablePeriod
		hx[i] = tableX[p]
		hy[i] = tableY[p]
	}
	x, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("alloc x (%s): %v", name, err)
	}
	y, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		x.Close()
		t.Fatalf("alloc y (%s): %v", name, err)
	}
	out, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		x.Close()
		y.Close()
		t.Fatalf("alloc out (%s): %v", name, err)
	}
	if err := x.CopyFromHost(hx); err != nil {
		t.Fatalf("copy x (%s): %v", name, err)
	}
	if err := y.CopyFromHost(hy); err != nil {
		t.Fatalf("copy y (%s): %v", name, err)
	}
	return &scorerShape{
		name:    name,
		n:       n,
		heldOut: heldOut,
		x:       x,
		y:       y,
		out:     out,
		hout:    make([]float32, n),
		ref:     ref,
	}
}

func (s *scorerShape) close() {
	s.x.Close()
	s.y.Close()
	s.out.Close()
}

func expectedScorerElem(a, x, y float32) float32 {
	acc := a*x + y
	for range scorerBaseIters {
		acc = float32(math.FMA(float64(acc), float64(float32(0.9999)), float64(float32(0.0001))))
	}
	return acc
}

func compileScorerKernel(t *testing.T, dev *cuda.Device, label, src string) (*cuda.Module, *cuda.Kernel) {
	t.Helper()
	if _, err := hotreload.ValidateSource(src, hotreload.CompileOptions{}); err != nil {
		t.Fatalf("ValidateSource(%s): %v", label, err)
	}
	cm, err := nvrtc.Compile(src,
		nvrtc.WithName(label+".cu"),
		nvrtc.WithDeviceArch(dev),
		nvrtc.WithNoCache(),
	)
	if err != nil {
		t.Fatalf("nvrtc.Compile(%s): %v", label, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule(%s): %v", label, err)
	}
	fn, err := mod.Function(scorerKernelName)
	if err != nil {
		mod.Close()
		t.Fatalf("Function(%s): %v", label, err)
	}
	return mod, fn
}

func launchScorerKernel(fn *cuda.Kernel, stream *cuda.Stream, sh *scorerShape) error {
	grid := uint32((sh.n + scorerBlockSize - 1) / scorerBlockSize)
	return fn.Grid(grid, 1, 1).
		Block(scorerBlockSize, 1, 1).
		On(stream).
		Launch(sh.x, sh.y, sh.out, scorerAlpha, int32(sh.n))
}

func syncScorerStream(t *testing.T, stream *cuda.Stream) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("stream.Synchronize: %v", err)
	}
}

func checkScorerParity(t *testing.T, stream *cuda.Stream, fn *cuda.Kernel, sh *scorerShape) (maxErr float64, ok bool) {
	t.Helper()
	if err := sh.out.MemsetAsync(0xff, stream); err != nil {
		t.Fatalf("poison output (%s): %v", sh.name, err)
	}
	if err := launchScorerKernel(fn, stream, sh); err != nil {
		t.Fatalf("launch parity (%s): %v", sh.name, err)
	}
	syncScorerStream(t, stream)
	if err := sh.out.CopyToHost(sh.hout); err != nil {
		t.Fatalf("CopyToHost (%s): %v", sh.name, err)
	}
	ok = true
	for i, got := range sh.hout {
		want := float64(sh.ref[i%scorerTablePeriod])
		diff := math.Abs(float64(got) - want)
		if math.IsNaN(diff) || math.IsInf(diff, 0) {
			return math.NaN(), false
		}
		if diff > maxErr {
			maxErr = diff
		}
		if diff > 1e-4*(1+math.Abs(want)) {
			ok = false
		}
	}
	return maxErr, ok
}

func timeScorerSample(t *testing.T, stream *cuda.Stream, evStart, evEnd *cuda.Event, fn *cuda.Kernel, sh *scorerShape, nv *scorerNVML) hotreload.Sample {
	t.Helper()
	if err := evStart.Record(stream); err != nil {
		t.Fatalf("evStart.Record: %v", err)
	}
	if err := launchScorerKernel(fn, stream, sh); err != nil {
		t.Fatalf("launch (%s): %v", sh.name, err)
	}
	if err := evEnd.Record(stream); err != nil {
		t.Fatalf("evEnd.Record: %v", err)
	}
	syncScorerStream(t, stream)
	dur, err := evEnd.ElapsedSince(evStart)
	if err != nil {
		t.Fatalf("ElapsedSince: %v", err)
	}
	clk, pwr, throttle := nv.sample()
	return hotreload.Sample{
		DurationNS:      dur.Nanoseconds(),
		ClockMHz:        clk,
		PowerW:          pwr,
		ThrottleReasons: throttle,
	}
}

func measureScorerShape(
	t *testing.T,
	stream *cuda.Stream,
	evStart, evEnd *cuda.Event,
	baseFn, candFn *cuda.Kernel,
	sh *scorerShape,
	nv *scorerNVML,
) (hotreload.ShapeMeasurement, float64, float64) {
	t.Helper()

	maxErr, pass := checkScorerParity(t, stream, candFn, sh)
	for range scorerWarmupRuns {
		if err := launchScorerKernel(baseFn, stream, sh); err != nil {
			t.Fatalf("warmup baseline (%s): %v", sh.name, err)
		}
		if err := launchScorerKernel(candFn, stream, sh); err != nil {
			t.Fatalf("warmup candidate (%s): %v", sh.name, err)
		}
	}
	syncScorerStream(t, stream)

	blocks := make([]hotreload.ABBABlock, scorerABBABlocks)
	aSamples := make([]float64, 0, scorerABBABlocks*2)
	bSamples := make([]float64, 0, scorerABBABlocks*2)
	for i := range scorerABBABlocks {
		a1 := timeScorerSample(t, stream, evStart, evEnd, baseFn, sh, nv)
		b1 := timeScorerSample(t, stream, evStart, evEnd, candFn, sh, nv)
		b2 := timeScorerSample(t, stream, evStart, evEnd, candFn, sh, nv)
		a2 := timeScorerSample(t, stream, evStart, evEnd, baseFn, sh, nv)
		blocks[i] = hotreload.ABBABlock{A1: a1, B1: b1, B2: b2, A2: a2}
		aSamples = append(aSamples, float64(a1.DurationNS)/1e3, float64(a2.DurationNS)/1e3)
		bSamples = append(bSamples, float64(b1.DurationNS)/1e3, float64(b2.DurationNS)/1e3)
	}
	return hotreload.ShapeMeasurement{
		ShapeName:    sh.name,
		HeldOut:      sh.heldOut,
		ParityPassed: pass,
		MaxErr:       maxErr,
		Blocks:       blocks,
	}, medianUS(aSamples), medianUS(bSamples)
}

func medianUS(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func sha256Hex(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// TestScorerABBAAcceptanceNative validates hotreload.ScoreABBA end-to-end on a
// real GPU using NVRTC-compiled kernels, CUDA event timing, and NVML telemetry.
//
// Gated on HOTRELOAD_NATIVE_SCORER=1 and requires an inherited gpu-lock lease.
func TestScorerABBAAcceptanceNative(t *testing.T) {
	if os.Getenv("HOTRELOAD_NATIVE_SCORER") != "1" {
		t.Skip("native qualification pending: HOTRELOAD_NATIVE_SCORER=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)

	cudaDrvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	nvrtcMajor, nvrtcMinor, err := rawnvrtc.Version()
	if err != nil {
		t.Fatalf("nvrtc.Version: %v", err)
	}

	nv, closeNVML := openScorerNVML(t)
	defer closeNVML()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer stream.Close()

	evStart, err := dev.NewEvent()
	if err != nil {
		t.Fatalf("dev.NewEvent(start): %v", err)
	}
	defer evStart.Close()

	evEnd, err := dev.NewEvent()
	if err != nil {
		t.Fatalf("dev.NewEvent(end): %v", err)
	}
	defer evEnd.Close()

	// Compile baseline and 3 candidate variants for the live device arch.
	baseMod, baseFn := compileScorerKernel(t, dev, "baseline", scorerBaselineSource)
	defer baseMod.Close()
	identMod, identFn := compileScorerKernel(t, dev, "identical", scorerBaselineSource)
	defer identMod.Close()
	slowMod, slowFn := compileScorerKernel(t, dev, "slower", scorerSlowerSource)
	defer slowMod.Close()
	badMod, badFn := compileScorerKernel(t, dev, "broken_parity", scorerBrokenParitySource)
	defer badMod.Close()

	trainShape := newScorerShape(t, dev, "train_4m", 4<<20, false)
	defer trainShape.close()
	heldOutShape := newScorerShape(t, dev, "heldout_3m", 3<<20, true)
	defer heldOutShape.close()
	smallShape := newScorerShape(t, dev, "small_256k", 256<<10, false)
	defer smallShape.close()

	// Verify baseline parity before running candidate comparisons.
	if maxErr, ok := checkScorerParity(t, stream, baseFn, trainShape); !ok {
		t.Fatalf("baseline parity failed on %s: max_err=%g", trainShape.name, maxErr)
	}
	if maxErr, ok := checkScorerParity(t, stream, baseFn, heldOutShape); !ok {
		t.Fatalf("baseline parity failed on %s: max_err=%g", heldOutShape.name, maxErr)
	}
	if maxErr, ok := checkScorerParity(t, stream, baseFn, smallShape); !ok {
		t.Fatalf("baseline parity failed on %s: max_err=%g", smallShape.name, maxErr)
	}

	refDigest := sha256Hex(scorerBaselineSource)
	cfg := hotreload.ScorerConfig{
		ScorerUID:        1001,
		WorkerUID:        1002,
		MinValidBlocks:   8,
		NoiseFloorPct:    1.0,
		MinZScore:        2.0,
		MaxThrottleRatio: 0.5,
		ScorerDigest:     sha256Hex("hotreload.ScoreABBA/v1"),
		ProbeDigest:      sha256Hex(fmt.Sprintf("cuda-event+nvml/%s/nvrtc-%d.%d", arch, nvrtcMajor, nvrtcMinor)),
	}

	cases := []struct {
		name        string
		src         string
		fn          *cuda.Kernel
		wantVerdict string
		wantOutcome string
		wantParity  bool
	}{
		{
			name:        "identical",
			src:         scorerBaselineSource,
			fn:          identFn,
			wantVerdict: hotreload.VerdictWithinNoise,
			wantOutcome: hotreload.OutcomeNoEffect,
			wantParity:  true,
		},
		{
			name:        "slower",
			src:         scorerSlowerSource,
			fn:          slowFn,
			wantVerdict: hotreload.VerdictSignificantRegression,
			wantOutcome: hotreload.OutcomeHurt,
			wantParity:  true,
		},
		{
			name:        "broken_parity",
			src:         scorerBrokenParitySource,
			fn:          badFn,
			wantVerdict: hotreload.VerdictInvalid,
			wantOutcome: hotreload.OutcomeInvalid,
			wantParity:  false,
		},
	}

	driverLabel := nv.driverVersion
	if driverLabel == "" {
		driverLabel = fmt.Sprintf("cuda-driver-%d", cudaDrvVer)
	}
	t.Logf("provenance: gpu=%q arch=%s driver=%s cuda_driver=%d nvrtc=%d.%d (%s) nvml=%v",
		devName, arch, driverLabel, cudaDrvVer, nvrtcMajor, nvrtcMinor, rawnvrtc.Path(), nv.available)
	t.Logf("workload: kernel=%s base_iters=%d extra_iters=%d shapes=[%s:%d, %s:%d] blocks=%d/shape (24 A + 24 B)",
		scorerKernelName, scorerBaseIters, scorerExtraIters,
		trainShape.name, trainShape.n, heldOutShape.name, heldOutShape.n, scorerABBABlocks)
	t.Logf("digests: scorer=%s probe=%s reference=%s",
		cfg.ScorerDigest[:16], cfg.ProbeDigest[:16], refDigest[:16])

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			trainMeas, trainMedA, trainMedB := measureScorerShape(t, stream, evStart, evEnd, baseFn, tc.fn, trainShape, nv)
			heldMeas, heldMedA, heldMedB := measureScorerShape(t, stream, evStart, evEnd, baseFn, tc.fn, heldOutShape, nv)

			res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
				SlotName:            scorerKernelName,
				BaselineDeviceArch:  arch,
				CandidateDeviceArch: arch,
				ReferenceDigest:     refDigest,
				CandidateDigest:     sha256Hex(tc.src),
				Train:               []hotreload.ShapeMeasurement{trainMeas},
				HeldOut:             []hotreload.ShapeMeasurement{heldMeas},
			})

			t.Logf("case=%s verdict=%s outcome=%s parity=%v held_out=%v train_med_us=(A:%.1f,B:%.1f) heldout_med_us=(A:%.1f,B:%.1f) mean_speedup=%.2f%% median_speedup=%.2f%% t=%.2f valid_blocks=%d rejected=%d throttled=%d reason=%q",
				tc.name, res.Verdict, res.Outcome, res.ParityPassed, res.HeldOutPassed,
				trainMedA, trainMedB, heldMedA, heldMedB,
				res.MeanSpeedupPct, res.MedianSpeedupPct, res.TStat,
				res.ValidBlocks, res.RejectedBlocks, res.ThrottledSamples, res.Reason)

			if res.Verdict != tc.wantVerdict {
				t.Errorf("verdict = %q, want %q (reason: %s)", res.Verdict, tc.wantVerdict, res.Reason)
			}
			if res.Outcome != tc.wantOutcome {
				t.Errorf("outcome = %q, want %q (reason: %s)", res.Outcome, tc.wantOutcome, res.Reason)
			}
			if res.ParityPassed != tc.wantParity {
				t.Errorf("parity_passed = %v, want %v", res.ParityPassed, tc.wantParity)
			}
			if res.ScorerDigest != cfg.ScorerDigest || res.ProbeDigest != cfg.ProbeDigest || res.ReferenceDigest != refDigest {
				t.Errorf("provenance digests mismatch: got (%q, %q, %q)", res.ScorerDigest, res.ProbeDigest, res.ReferenceDigest)
			}
		})
	}

	// Case 4: missing held-out shapes must fail closed as VerdictInvalid.
	t.Run("missing_heldout", func(t *testing.T) {
		trainMeas, trainMedA, trainMedB := measureScorerShape(t, stream, evStart, evEnd, baseFn, identFn, trainShape, nv)
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			SlotName:            scorerKernelName,
			BaselineDeviceArch:  arch,
			CandidateDeviceArch: arch,
			ReferenceDigest:     refDigest,
			CandidateDigest:     sha256Hex(scorerBaselineSource),
			Train:               []hotreload.ShapeMeasurement{trainMeas},
		})
		t.Logf("case=missing_heldout verdict=%s outcome=%s parity=%v held_out=%v train_med_us=(A:%.1f,B:%.1f) reason=%q",
			res.Verdict, res.Outcome, res.ParityPassed, res.HeldOutPassed, trainMedA, trainMedB, res.Reason)
		if res.Verdict != hotreload.VerdictInvalid || res.Outcome != hotreload.OutcomeInvalid {
			t.Errorf("verdict/outcome = %q/%q, want invalid/invalid (reason: %s)", res.Verdict, res.Outcome, res.Reason)
		}
		if res.HeldOutPassed {
			t.Errorf("held_out_passed = true, want false")
		}
	})

	// Case 5: heterogeneous mixed-direction measurements (faster on small train
	// shape, slower on large held-out shape) must not award a significant win or
	// regression, and strict UID isolation must reject zero or equal UIDs.
	t.Run("sign_disagreement_and_uid_isolation", func(t *testing.T) {
		smallMeas, smallMedA, smallMedB := measureScorerShape(t, stream, evStart, evEnd, slowFn, baseFn, smallShape, nv)
		largeMeas, largeMedA, largeMedB := measureScorerShape(t, stream, evStart, evEnd, baseFn, slowFn, heldOutShape, nv)

		req := hotreload.ScoreRequest{
			SlotName:            scorerKernelName,
			BaselineDeviceArch:  arch,
			CandidateDeviceArch: arch,
			ReferenceDigest:     refDigest,
			CandidateDigest:     sha256Hex(scorerSlowerSource),
			Train:               []hotreload.ShapeMeasurement{smallMeas},
			HeldOut:             []hotreload.ShapeMeasurement{largeMeas},
		}
		res := hotreload.ScoreABBA(cfg, req)
		t.Logf("case=sign_disagreement verdict=%s outcome=%s parity=%v held_out=%v small_med_us=(A:%.1f,B:%.1f) large_med_us=(A:%.1f,B:%.1f) mean_speedup=%.2f%% median_speedup=%.2f%% mean_delta_ns=%.1f t=%.2f reason=%q",
			res.Verdict, res.Outcome, res.ParityPassed, res.HeldOutPassed,
			smallMedA, smallMedB, largeMedA, largeMedB,
			res.MeanSpeedupPct, res.MedianSpeedupPct, res.MeanDeltaNS, res.TStat, res.Reason)
		if res.Verdict != hotreload.VerdictWithinNoise || res.Outcome != hotreload.OutcomeNoEffect {
			t.Errorf("sign_disagreement verdict/outcome = %q/%q, want within_noise/no_effect (reason: %s)",
				res.Verdict, res.Outcome, res.Reason)
		}

		for _, uidTC := range []struct {
			name      string
			scorerUID int
			workerUID int
		}{
			{"zero_scorer_uid", 0, 1002},
			{"zero_worker_uid", 1001, 0},
			{"both_zero_uids", 0, 0},
			{"equal_uids", 1001, 1001},
		} {
			badCfg := cfg
			badCfg.ScorerUID = uidTC.scorerUID
			badCfg.WorkerUID = uidTC.workerUID
			uidRes := hotreload.ScoreABBA(badCfg, req)
			if uidRes.Verdict != hotreload.VerdictInvalid || uidRes.Outcome != hotreload.OutcomeInvalid || !strings.Contains(uidRes.Reason, "UID") {
				t.Errorf("uid_isolation/%s: got verdict=%q outcome=%q reason=%q, want invalid with UID reason",
					uidTC.name, uidRes.Verdict, uidRes.Outcome, uidRes.Reason)
			}
		}
	})

	t.Logf("nvml_summary: available=%v samples=%d sm_clock_mhz=[%d..%d] max_power_w=%.1f throttle_hits=%d",
		nv.available, nv.samples, nv.minClockMHz, nv.maxClockMHz, nv.maxPowerW, nv.throttleHits)
}
