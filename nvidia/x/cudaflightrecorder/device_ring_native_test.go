package cudaflightrecorder_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/cuptiversion"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
	"github.com/tmc/lib/nvidia/x/cuptisass"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const nativeDeviceRingEnv = "CUDA_FLIGHTRECORDER_NATIVE"

func checkNativeDeviceRingGate() error {
	if os.Getenv(nativeDeviceRingEnv) != "1" {
		return fmt.Errorf("device ring native qualification: %w", cudaerrors.ErrHardwarePending)
	}
	return nil
}

func TestDeviceRingNativeClosedGateControl(t *testing.T) {
	if os.Getenv(nativeDeviceRingEnv) == "1" {
		t.Skip("this control covers the closed case")
	}
	err := checkNativeDeviceRingGate()
	if !errors.Is(err, cudaerrors.ErrHardwarePending) {
		t.Fatalf("checkNativeDeviceRingGate() = %v, want %v", err, cudaerrors.ErrHardwarePending)
	}
}

func openDeviceRingNativeGate(t *testing.T) (*cuda.Device, *cuda.Stream) {
	t.Helper()
	if os.Getenv(nativeDeviceRingEnv) != "1" {
		t.Skip("native qualification pending: CUDA_FLIGHTRECORDER_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	cudatest.NVCC(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	if err := cupti.Load(""); err != nil {
		t.Fatalf("cupti.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	libs, _ := cudaflightrecorder.ReadLoadedCUDALibraries("/proc", os.Getpid())
	t.Logf("device=%q arch=sm_%d%d loaded_libs=%v", devName, maj, minCC, libs)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })
	return dev, stream
}

func compileDeviceRingModule(t *testing.T, ctx context.Context, dev *cuda.Device, name, src string) *nvrtcx.CompiledModule {
	t.Helper()
	var tryTargets []string
	if maj, minCC, err := dev.ComputeCapability(); err == nil {
		tryTargets = append(tryTargets, fmt.Sprintf("sm_%d%da", maj, minCC), fmt.Sprintf("sm_%d%d", maj, minCC))
	} else {
		tryTargets = []string{"sm_121a", "sm_121", "sm_89"}
	}
	var cm *nvrtcx.CompiledModule
	var lastErr error
	for _, arch := range tryTargets {
		var err error
		cm, err = nvrtcx.Compile(
			src,
			nvrtcx.WithContext(ctx),
			nvrtcx.WithName(name),
			nvrtcx.WithPhysicalArchTarget(arch),
			nvrtcx.WithStandard("c++17"),
		)
		if err == nil {
			break
		}
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		lastErr = err
	}
	if cm == nil {
		t.Fatalf("compile %s (targets %v): %v", name, tryTargets, lastErr)
	}
	return cm
}

func setupPMHostConfig(t *testing.T, deviceIndex uint32, metric string) (uintptr, []byte) {
	t.Helper()
	v, err := cuptipmsampling.CheckVersion()
	if err != nil {
		t.Fatalf("cuptipmsampling.CheckVersion: %v", err)
	}
	chip, err := cuptisass.DeviceChipName(deviceIndex)
	if err != nil {
		t.Fatalf("DeviceChipName: %v", err)
	}
	availability, err := cuptipmsampling.CounterAvailability(deviceIndex)
	if err != nil {
		t.Fatalf("CounterAvailability: %v", err)
	}
	chipBytes := append([]byte(chip), 0)
	var pin runtime.Pinner
	pin.Pin(&chipBytes[0])
	pin.Pin(&availability[0])
	t.Cleanup(pin.Unpin)

	init := cupti.ProfilerHostInitializeParams{
		ProfilerType:              cupti.ProfilerTypePmSampling,
		PChipName:                 uintptr(unsafe.Pointer(&chipBytes[0])),
		PCounterAvailabilityImage: uintptr(unsafe.Pointer(&availability[0])),
	}
	// cupti_profiler_host.h appends pSinglePassMetricSetName at CUDA 13.2;
	// see the table in x/cuptirange/layout.go.
	layout, ok := cuptiversion.Admitted(v, cuptiversion.PMSampling)
	if !ok {
		t.Fatalf("CUPTI %d is not admitted for PM sampling", v)
	}
	init.StructSize = uint(unsafe.Offsetof(init.PHostObject) + unsafe.Sizeof(init.PHostObject))
	if layout >= 130202 {
		init.StructSize = uint(unsafe.Sizeof(init))
	}
	if err := cupti.ProfilerHostInitialize(&init); err != nil {
		t.Fatalf("ProfilerHostInitialize: %v", err)
	}
	t.Cleanup(func() {
		p := cupti.ProfilerHostDeinitializeParams{PHostObject: init.PHostObject}
		p.StructSize = uint(unsafe.Sizeof(p))
		_ = cupti.ProfilerHostDeinitialize(&p)
	})

	name := append([]byte(metric), 0)
	names := []uintptr{uintptr(unsafe.Pointer(&name[0]))}
	pin.Pin(&name[0])
	pin.Pin(&names[0])
	add := cupti.ProfilerHostConfigAddMetricsParams{
		PHostObject:   init.PHostObject,
		PpMetricNames: uintptr(unsafe.Pointer(&names[0])),
		NumMetrics:    1,
	}
	add.StructSize = uint(unsafe.Sizeof(add))
	if err := cupti.ProfilerHostConfigAddMetrics(&add); err != nil {
		t.Fatalf("ProfilerHostConfigAddMetrics: %v", err)
	}
	size := cupti.ProfilerHostGetConfigImageSizeParams{PHostObject: init.PHostObject}
	size.StructSize = uint(unsafe.Sizeof(size))
	if err := cupti.ProfilerHostGetConfigImageSize(&size); err != nil {
		t.Fatalf("ProfilerHostGetConfigImageSize: %v", err)
	}
	config := make([]byte, size.ConfigImageSize)
	pin.Pin(&config[0])
	get := cupti.ProfilerHostGetConfigImageParams{
		PHostObject:     init.PHostObject,
		ConfigImageSize: uint(len(config)),
		PConfigImage:    uintptr(unsafe.Pointer(&config[0])),
	}
	get.StructSize = uint(unsafe.Sizeof(get))
	if err := cupti.ProfilerHostGetConfigImage(&get); err != nil {
		t.Fatalf("ProfilerHostGetConfigImage: %v", err)
	}
	return init.PHostObject, config
}

func evaluatePMSample(host uintptr, image []byte, index uint, metric string) (float64, error) {
	name := append([]byte(metric), 0)
	names := []uintptr{uintptr(unsafe.Pointer(&name[0]))}
	value := math.NaN()
	var pin runtime.Pinner
	pin.Pin(&name[0])
	pin.Pin(&names[0])
	pin.Pin(&value)
	pin.Pin(&image[0])
	defer pin.Unpin()
	p := cupti.ProfilerHostEvaluateToGpuValuesParams{
		PHostObject:          host,
		PCounterDataImage:    uintptr(unsafe.Pointer(&image[0])),
		CounterDataImageSize: uint(len(image)),
		RangeIndex:           index,
		PpMetricNames:        uintptr(unsafe.Pointer(&names[0])),
		NumMetrics:           1,
		PMetricValues:        uintptr(unsafe.Pointer(&value)),
	}
	p.StructSize = uint(unsafe.Sizeof(p))
	if err := cupti.ProfilerHostEvaluateToGpuValues(&p); err != nil {
		return 0, err
	}
	return value, nil
}

func TestNativeDeviceRingLookback(t *testing.T) {
	dev, stream := openDeviceRingNativeGate(t)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	reg, err := iket.NewNames("step_stage")
	if err != nil {
		t.Fatal(err)
	}
	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void ring_step_kernel(unsigned char* prof, unsigned int* out, unsigned long long cycles) {
	iket_warp_begin(prof);
	iket_range_token tok = iket_range_start(prof, ID_STEP_STAGE);
	unsigned long long c0 = clock64();
	unsigned int acc = threadIdx.x;
	while (clock64() - c0 < cycles) {
		acc = acc * 1664525u + 1013904223u;
	}
	if (threadIdx.x == 0) {
		out[blockIdx.x] = acc;
	}
	iket_range_end(prof, tok);
	iket_warp_end(prof);
}
`
	cm := compileDeviceRingModule(t, ctx, dev, "ring_step_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()
	fn, err := mod.Function("ring_step_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	iketCfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 64,
	}
	zeroIKET, err := iket.NewBuffer(iketCfg)
	if err != nil {
		t.Fatal(err)
	}
	hostIKET := make([]byte, len(zeroIKET))
	copy(hostIKET, zeroIKET)

	dIKET, err := cudamem.Alloc[byte](dev, len(zeroIKET))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dIKET.Free() }()
	if err := dIKET.CopyFromHost(zeroIKET); err != nil {
		t.Fatal(err)
	}
	dOut, err := cudamem.Alloc[uint32](dev, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dOut.Free() }()

	consumer, err := iket.NewLiveConsumer(iketCfg, iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "ring_step_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	})
	if err != nil {
		t.Fatal(err)
	}

	// Start CUPTI activity session.
	actSess, err := cuptiactivity.Start(cuptiactivity.Config{
		Kinds:       []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel},
		BufferBytes: 1 << 20,
		MaxBuffers:  32,
		MaxRecords:  65536,
	})
	if actSess != nil {
		defer func() { _ = actSess.Close() }()
	}
	if err != nil {
		t.Fatalf("cuptiactivity.Start: %v", err)
	}
	var seenAct int

	// Start CUPTI PM sampling session.
	const metric = "sm__cycles_elapsed.avg"
	pmHost, pmConfig := setupPMHostConfig(t, 0, metric)
	pmSess, err := cuptipmsampling.NewSession(cuptipmsampling.Config{
		DeviceIndex:      0,
		ConfigImage:      pmConfig,
		MetricNames:      []string{metric},
		MaxSamples:       65536,
		SamplingInterval: uint64((5 * time.Millisecond).Nanoseconds()),
		TriggerMode:      cuptipmsampling.TriggerModeTimeInterval,
		AppendMode:       cuptipmsampling.AppendModeKeepLatest,
	})
	if pmSess != nil {
		defer func() { _ = pmSess.Close() }()
	}
	if err != nil {
		t.Fatalf("cuptipmsampling.NewSession: %v", err)
	}
	if err := pmSess.Start(); err != nil {
		t.Fatalf("pmSess.Start: %v", err)
	}
	defer func() { _ = pmSess.Stop() }()
	var seenPM uint

	const (
		lookbackWindow = 1500 * time.Millisecond
		stepThreshold  = 25 * time.Millisecond
	)
	rec, err := cudaflightrecorder.New(cudaflightrecorder.Config{
		Window:   lookbackWindow,
		Capacity: 65536,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		t.Fatal(err)
	}
	defer rec.Stop()

	ring, err := cudaflightrecorder.NewDeviceRing(rec, cudaflightrecorder.DeviceRingConfig{
		Window:               lookbackWindow,
		StepLatencyThreshold: stepThreshold,
		ActivityPoller: func() ([]cuptiactivity.Record, error) {
			_ = cupti.ActivityFlushAll(0)
			res := actSess.Result()
			if len(res.Records) <= seenAct {
				return nil, nil
			}
			out := res.Records[seenAct:]
			seenAct = len(res.Records)
			return out, nil
		},
		PMPoller: func() ([]cuptipmsampling.Sample, error) {
			dec, err := pmSess.Decode()
			if err != nil {
				return nil, err
			}
			if dec.Info.NumCompletedSamples <= seenPM {
				return nil, nil
			}
			img := pmSess.CounterData()
			var out []cuptipmsampling.Sample
			for idx := seenPM; idx < dec.Info.NumCompletedSamples; idx++ {
				info, err := pmSess.SampleInfo(idx)
				if err != nil {
					continue
				}
				val, err := evaluatePMSample(pmHost, img, idx, metric)
				if err != nil || math.IsNaN(val) {
					continue
				}
				out = append(out, cuptipmsampling.Sample{
					Index:          idx,
					StartTimestamp: info.StartTimestamp,
					EndTimestamp:   info.EndTimestamp,
					DurationNs:     info.EndTimestamp - info.StartTimestamp,
					Values:         map[string]float64{metric: val},
				})
			}
			seenPM = dec.Info.NumCompletedSamples
			return out, nil
		},
		RequireNonEmpty: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	pIKET := uint64(dIKET.Ptr())
	pOut := uint64(dOut.Ptr())

	launchStep := func(cycles uint64, launches int) (int64, int64) {
		if err := dIKET.CopyFromHost(zeroIKET); err != nil {
			t.Fatalf("CopyFromHost zeroIKET: %v", err)
		}
		t0, err := cupti.GetTimestamp()
		if err != nil {
			t.Fatalf("GetTimestamp start: %v", err)
		}
		args := []unsafe.Pointer{
			unsafe.Pointer(&pIKET),
			unsafe.Pointer(&pOut),
			unsafe.Pointer(&cycles),
		}
		for range launches {
			if err := stream.WithHandle(func(raw driver.Stream) error {
				return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
			}); err != nil {
				t.Fatalf("Launch: %v", err)
			}
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize: %v", err)
		}
		t1, err := cupti.GetTimestamp()
		if err != nil {
			t.Fatalf("GetTimestamp end: %v", err)
		}
		if err := dIKET.CopyToHost(hostIKET); err != nil {
			t.Fatalf("CopyToHost hostIKET: %v", err)
		}
		ranges, _, _, err := consumer.DrainAndReset(hostIKET)
		if err != nil {
			t.Fatalf("DrainAndReset: %v", err)
		}
		for _, r := range ranges {
			rCopy := r
			ring.PushIKETEvent(cudaflightrecorder.DeviceRingIKETEvent{
				TimestampNs: int64(t0) + int64(r.EndTs-r.StartTs)/2,
				StartTs:     r.StartTs,
				EndTs:       r.EndTs,
				DurationNs:  r.EndTs - r.StartTs,
				Name:        "step_stage",
				Kind:        "range",
				Range:       &rCopy,
			})
		}
		return int64(t0), int64(t1)
	}

	// Run 30 fast steps across ~3.0 seconds (~100 ms spacing), then inject a slow step at t = 3.0s (> 25 ms).
	var snapBuf bytes.Buffer
	var triggeredManifest *cudaflightrecorder.Manifest
	var triggeredLB *cudaflightrecorder.DeviceRingLookback

	startWall := time.Now()
	for step := 1; step <= 30; step++ {
		targetElapsed := time.Duration(step-1) * 100 * time.Millisecond
		if d := targetElapsed - time.Since(startWall); d > 0 {
			time.Sleep(d)
		}
		var s0, s1 int64
		if step < 30 {
			s0, s1 = launchStep(100_000, 1) // ~0.1 ms fast step
		} else {
			// Wait until t >= 3.0s, then inject a slow GPU step (> 25 ms).
			if d := 3*time.Second - time.Since(startWall); d > 0 {
				time.Sleep(d)
			}
			s0, s1 = launchStep(15_000_000, 8)
			for time.Duration(s1-s0) <= stepThreshold {
				_, s1 = launchStep(30_000_000, 8)
			}
		}
		manifest, lb, err := ring.ObserveStep(ctx, &snapBuf, step, "decode", s0, s1)
		if err != nil {
			t.Fatalf("step %d ObserveStep: %v", step, err)
		}
		if step < 30 && manifest != nil {
			t.Fatalf("fast step %d unexpectedly triggered (dur=%v)", step, time.Duration(s1-s0))
		}
		if step == 30 {
			triggeredManifest = manifest
			triggeredLB = lb
		}
	}

	if triggeredManifest == nil || triggeredLB == nil {
		t.Fatal("slow step 30 at t=3.0s did not trigger DeviceRing snapshot")
	}
	bundle, err := cudaflightrecorder.ReadBundle(&snapBuf)
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	decodedLB, err := cudaflightrecorder.DecodeDeviceRingLookback(bundle)
	if err != nil {
		t.Fatalf("DecodeDeviceRingLookback: %v", err)
	}
	if len(decodedLB.Activities) == 0 || len(decodedLB.PMSamples) == 0 || len(decodedLB.IKETEvents) == 0 {
		t.Fatalf("expected non-empty activities (%d), pm_samples (%d), and iket_events (%d) in lookback window",
			len(decodedLB.Activities), len(decodedLB.PMSamples), len(decodedLB.IKETEvents))
	}
	if decodedLB.EvictedSteps == 0 || decodedLB.EvictedActivities == 0 || decodedLB.EvictedIKETEvents == 0 {
		t.Fatalf("expected earlier records (< t - W) to be evicted: evicted_steps=%d evicted_activities=%d evicted_pm=%d evicted_iket=%d",
			decodedLB.EvictedSteps, decodedLB.EvictedActivities, decodedLB.EvictedPMSamples, decodedLB.EvictedIKETEvents)
	}

	t.Logf("Native DeviceRing Lookback on GPU: window=%v retained=(steps=%d, activities=%d, pm_samples=%d, iket_events=%d) evicted=(steps=%d, activities=%d, pm_samples=%d, iket_events=%d)",
		lookbackWindow,
		len(decodedLB.Steps), len(decodedLB.Activities), len(decodedLB.PMSamples), len(decodedLB.IKETEvents),
		decodedLB.EvictedSteps, decodedLB.EvictedActivities, decodedLB.EvictedPMSamples, decodedLB.EvictedIKETEvents)
}

func TestNativeDeviceRingOverheadABBA(t *testing.T) {
	dev, stream := openDeviceRingNativeGate(t)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	reg, err := iket.NewNames("stage_0", "stage_1", "stage_2", "stage_3")
	if err != nil {
		t.Fatal(err)
	}

	kernelBody := `
__device__ __forceinline__ void spin_stage(iket_u64 cycles, volatile unsigned int* sink) {
	iket_u64 c0 = clock64();
	unsigned int acc = 0u;
	while (clock64() - c0 < cycles) {
		acc += 1u;
	}
	if (acc == 0xffffffffu && sink != nullptr) {
		*sink = acc;
	}
}

__device__ void run_step_body(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	__syncthreads();
	iket_u64 t0 = 0ull;
	if (threadIdx.x == 0u) {
		t0 = iket_now();
	}
	__syncthreads();

	iket_warp_begin(prof);
	for (int i = 0; i < iters; i++) {
		iket_range_push(prof, ID_STAGE_0, i);
		spin_stage(stage_cycles, sink);
		iket_range_pop(prof);

		iket_range_push(prof, ID_STAGE_1, i);
		spin_stage(stage_cycles, sink);
		iket_range_pop(prof);

		iket_range_push(prof, ID_STAGE_2, i);
		spin_stage(stage_cycles, sink);
		iket_range_pop(prof);

		iket_range_push(prof, ID_STAGE_3, i);
		spin_stage(stage_cycles, sink);
		iket_range_pop(prof);
		__syncthreads();
	}
	iket_warp_end(prof);

	__syncthreads();
	if (threadIdx.x == 0u) {
		iket_u64 t1 = iket_now();
		*span_out = (t1 > t0) ? (t1 - t0) : 1ull;
	}
}
`
	tracedSrc := iket.Header + "\n" + reg.HeaderDefines("ID_") + kernelBody + `
extern "C" __global__ void ring_abba_traced_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_step_body(prof, span_out, stage_cycles, iters, sink);
}
`
	untracedSrc := "#define CUDAPROFILE_DISABLE 1\n" + iket.Header + "\n" + reg.HeaderDefines("ID_") + kernelBody + `
extern "C" __global__ void ring_abba_untraced_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_step_body(prof, span_out, stage_cycles, iters, sink);
}
`
	tracedCM := compileDeviceRingModule(t, ctx, dev, "ring_abba_traced.cu", tracedSrc)
	tracedMod, err := tracedCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule traced: %v", err)
	}
	defer func() { _ = tracedMod.Close() }()
	tracedFn, err := tracedMod.Function("ring_abba_traced_kernel")
	if err != nil {
		t.Fatal(err)
	}

	untracedCM := compileDeviceRingModule(t, ctx, dev, "ring_abba_untraced.cu", untracedSrc)
	untracedMod, err := untracedCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule untraced: %v", err)
	}
	defer func() { _ = untracedMod.Close() }()
	untracedFn, err := untracedMod.Function("ring_abba_untraced_kernel")
	if err != nil {
		t.Fatal(err)
	}

	grid := [3]int{1, 1, 1}
	block := [3]int{128, 1, 1}
	iketCfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 4096,
	}
	zeroBuf, err := iket.NewBuffer(iketCfg)
	if err != nil {
		t.Fatal(err)
	}
	hostBuf := make([]byte, len(zeroBuf))
	copy(hostBuf, zeroBuf)

	dBuf, err := cudamem.Alloc[byte](dev, len(zeroBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Free() }()
	if err := dBuf.CopyFromHost(zeroBuf); err != nil {
		t.Fatal(err)
	}
	dSpan, err := cudamem.Alloc[uint64](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSpan.Free() }()
	dSink, err := cudamem.Alloc[uint32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSink.Free() }()

	consumer, err := iket.NewLiveConsumer(iketCfg, iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "ring_abba_traced_kernel",
		Grid:       grid,
		Block:      block,
		Names:      reg.Map(),
	})
	if err != nil {
		t.Fatal(err)
	}

	// Start CUPTI activity + PM sampling for the RingEnabled arm.
	actSess, err := cuptiactivity.Start(cuptiactivity.Config{
		Kinds:       []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel},
		BufferBytes: 1 << 20,
		MaxBuffers:  32,
		MaxRecords:  65536,
	})
	if actSess != nil {
		defer func() { _ = actSess.Close() }()
	}
	if err != nil {
		t.Fatalf("cuptiactivity.Start: %v", err)
	}

	const metric = "sm__cycles_elapsed.avg"
	_, pmConfig := setupPMHostConfig(t, 0, metric)
	pmSess, err := cuptipmsampling.NewSession(cuptipmsampling.Config{
		DeviceIndex:      0,
		ConfigImage:      pmConfig,
		MetricNames:      []string{metric},
		MaxSamples:       65536,
		SamplingInterval: uint64((10 * time.Millisecond).Nanoseconds()),
		TriggerMode:      cuptipmsampling.TriggerModeTimeInterval,
		AppendMode:       cuptipmsampling.AppendModeKeepLatest,
	})
	if pmSess != nil {
		defer func() { _ = pmSess.Close() }()
	}
	if err != nil {
		t.Fatalf("cuptipmsampling.NewSession: %v", err)
	}
	if err := pmSess.Start(); err != nil {
		t.Fatalf("pmSess.Start: %v", err)
	}
	defer func() { _ = pmSess.Stop() }()

	rec, err := cudaflightrecorder.New(cudaflightrecorder.Config{
		Window:   10 * time.Second,
		Capacity: 65536,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		t.Fatal(err)
	}
	defer rec.Stop()

	ring, err := cudaflightrecorder.NewDeviceRing(rec, cudaflightrecorder.DeviceRingConfig{
		Window:               10 * time.Second,
		StepLatencyThreshold: 10 * time.Second,
		IKETConsumer:         consumer,
		IKETBuffer:           hostBuf,
	})
	if err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	pSpan := uint64(dSpan.Ptr())
	pSink := uint64(dSink.Ptr())
	stageCycles := uint64(1_200_000)
	iters := int32(1)
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
		unsafe.Pointer(&pSpan),
		unsafe.Pointer(&stageCycles),
		unsafe.Pointer(&iters),
		unsafe.Pointer(&pSink),
	}

	stepSeq := 0
	runArm := func(ringEnabled bool) uint64 {
		stepSeq++
		fn := untracedFn
		if ringEnabled {
			fn = tracedFn
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{128, 1, 1}, 0, raw, args)
		}); err != nil {
			t.Fatalf("Launch(ringEnabled=%v): %v", ringEnabled, err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize(ringEnabled=%v): %v", ringEnabled, err)
		}
		var span [1]uint64
		if err := dSpan.CopyToHost(span[:]); err != nil {
			t.Fatalf("CopyToHost span: %v", err)
		}
		if ringEnabled {
			ring.RecordStep(stepSeq, "decode", int64(stepSeq*1_000_000), int64(stepSeq*1_000_000)+int64(span[0]))
		}
		return span[0]
	}

	// Thermal & clock warmup before Trial 0.
	for range 12 {
		_ = runArm(false)
		_ = runArm(true)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}
	if _, err := ring.PollIKET(0); err != nil {
		t.Fatalf("warmup PollIKET: %v", err)
	}

	const nPairs = 20
	abba := make([]iket.ABBASpanBlock, nPairs)
	control := make([]iket.ABBASpanBlock, nPairs)
	for i := range nPairs {
		abba[i] = iket.ABBASpanBlock{
			Untraced1: runArm(false),
			Traced1:   runArm(true),
			Traced2:   runArm(true),
			Untraced2: runArm(false),
		}
		control[i] = iket.ABBASpanBlock{
			Untraced1: runArm(false),
			Traced1:   runArm(false),
			Traced2:   runArm(false),
			Untraced2: runArm(false),
		}
	}

	rep, err := iket.MeasureInstrumentationOverhead(abba, control)
	if err != nil {
		t.Fatalf("MeasureInstrumentationOverhead: %v", err)
	}

	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("Native DeviceRing ABBA overhead on %s (sm_%d%d): N=%d disabled_median=%.1fns enabled_median=%.1fns delta_median=%.1fns (%.3f%%) wins=%d losses=%d ties=%d sign_p=%.4g | AA_control: N=%d noise_floor_delta=%.1fns (%.3f%%) control_sign_p=%.4g",
		strings.TrimSpace(fmt.Sprint(devName)), maj, minCC,
		rep.Pairs, rep.MedianUntracedNs, rep.MedianTracedNs, rep.MedianDeltaNs, rep.OverheadPct,
		rep.TracedSlower, rep.TracedFaster, rep.Ties, rep.SignPValue,
		rep.ControlPairs, rep.NoiseFloorDeltaNs, rep.NoiseFloorPct, rep.ControlSignPValue)

	if rep.OverheadPct >= 1.0 {
		t.Fatalf("steady-state DeviceRing ABBA overhead %.3f%% exceeds 1.0%% target (disabled=%.1fns enabled=%.1fns noise_floor=%.3f%%)",
			rep.OverheadPct, rep.MedianUntracedNs, rep.MedianTracedNs, rep.NoiseFloorPct)
	}

	_, refusedErr := iket.ComputeABBAOverhead(nil)
	plantedSum, err := iket.ComputeABBAOverhead([]iket.ABBASpanBlock{
		{Untraced1: 100_000, Traced1: 120_000, Traced2: 120_000, Untraced2: 100_000},
	})
	if err != nil {
		t.Fatal(err)
	}
	plantedCaught := 0
	if plantedSum.OverheadPct >= 19.9 {
		plantedCaught = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "ComputeABBAOverhead(nil)", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "Synthetic +20% overhead block", Reported: plantedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}
