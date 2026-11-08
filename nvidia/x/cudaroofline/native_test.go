package cudaroofline_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func checkNativeGate(getenv func(string) string) error {
	if getenv("CUDAROOFLINE_NATIVE_TEST") != "1" {
		return fmt.Errorf("native qualification pending: CUDAROOFLINE_NATIVE_TEST=1 required: %w", cudaerrors.ErrHardwarePending)
	}
	if _, err := cudalock.Inherited(getenv); err != nil {
		return fmt.Errorf("native gate enabled but %v: run under gpu-lock", err)
	}
	return nil
}

func TestNativeGateClosedControl(t *testing.T) {
	err := checkNativeGate(func(string) string { return "" })
	if !errors.Is(err, cudaerrors.ErrHardwarePending) {
		t.Fatalf("closed gate err = %v, want ErrHardwarePending", err)
	}
	if !strings.HasPrefix(err.Error(), "native qualification pending") {
		t.Fatalf("closed gate err = %q, want prefix 'native qualification pending'", err.Error())
	}

	// Presence-only GPU_LOCK_HELD=1 must be rejected.
	lockErr := checkNativeGate(func(k string) string {
		switch k {
		case "CUDAROOFLINE_NATIVE_TEST", "GPU_LOCK_HELD":
			return "1"
		}
		return ""
	})
	if lockErr == nil || errors.Is(lockErr, cudaerrors.ErrHardwarePending) {
		t.Fatalf("presence-only lock err = %v, want non-pending lock error", lockErr)
	}
}

func compileRooflineModule(t *testing.T, ctx context.Context, dev *cuda.Device, name, src string) *nvrtcx.CompiledModule {
	t.Helper()
	maj, minCC, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}
	tryTargets := []string{
		fmt.Sprintf("sm_%d%da", maj, minCC),
		fmt.Sprintf("sm_%d%d", maj, minCC),
	}
	var cm *nvrtcx.CompiledModule
	var lastErr error
	for _, arch := range tryTargets {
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

const roofReadUint4Source = `
extern "C" __global__ void roof_read_uint4(const uint4* __restrict__ src, unsigned int* __restrict__ sink, int n) {
	unsigned int acc = 0;
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = gridDim.x * blockDim.x;
	for (int i = tid; i < n; i += stride * 4) {
		uint4 v0 = src[i];
		acc ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
		if (i + stride < n) {
			uint4 v1 = src[i + stride];
			acc ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
		}
		if (i + stride * 2 < n) {
			uint4 v2 = src[i + stride * 2];
			acc ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
		}
		if (i + stride * 3 < n) {
			uint4 v3 = src[i + stride * 3];
			acc ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
		}
	}
	if (acc == 0xdeadbeefu) {
		*sink = acc;
	}
}
`

func TestNativeColdBenchmarkSelfCheck(t *testing.T) {
	if err := checkNativeGate(os.Getenv); err != nil {
		if errors.Is(err, cudaerrors.ErrHardwarePending) {
			t.Skip(err.Error())
		}
		t.Fatal(err)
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
	t.Cleanup(func() { _ = dev.Close() })

	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	maj, minCC, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	t.Logf("device=%q arch=sm_%d%d driver=%d", devName, maj, minCC, drvVer)

	ceiling, err := cudaroofline.LookupDeviceCeiling(devName, cudaroofline.DeviceResident)
	if err != nil {
		arch := fmt.Sprintf("sm_%d%d", maj, minCC)
		ceiling, err = cudaroofline.LookupCeiling(arch, cudaroofline.DeviceResident)
		if err != nil {
			t.Fatalf("LookupCeiling(%q / %q): %v", devName, arch, err)
		}
	}
	model := cudaroofline.NewModelWithCeiling(ceiling)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	cm := compileRooflineModule(t, ctx, dev, "roof_read_uint4.cu", roofReadUint4Source)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	t.Cleanup(func() { _ = mod.Close() })

	fn, err := mod.Function("roof_read_uint4")
	if err != nil {
		t.Fatalf("Function(roof_read_uint4): %v", err)
	}

	// 16 MiB per buffer = 1,048,576 uint4 (16-byte) elements.
	// Fits inside both NVIDIA L4's 48 MiB L2 and NVIDIA GB10's 24 MiB L2.
	const (
		elemBytes   int64 = 16 << 20
		numUint4    int32 = int32(elemBytes / 16)
		timedRounds       = 5
	)
	slots, totalBytes, err := cudaroofline.ColdRingPlan(elemBytes, cudaroofline.DefaultMinWorkingSetBytes)
	if err != nil {
		t.Fatalf("ColdRingPlan: %v", err)
	}

	// Allocate one contiguous 512 MiB ring buffer and slice it into 32 distinct
	// 16 MiB slot pointers, plus one sink word.
	ringBuf, err := cudamem.Alloc[byte](dev, int(totalBytes))
	if err != nil {
		t.Fatalf("Alloc cold ring (%d MiB): %v", totalBytes>>20, err)
	}
	t.Cleanup(func() { _ = ringBuf.Free() })

	sinkBuf, err := cudamem.Alloc[uint32](dev, 1)
	if err != nil {
		t.Fatalf("Alloc sink: %v", err)
	}
	t.Cleanup(func() { _ = sinkBuf.Free() })

	basePtr := uint64(ringBuf.Ptr())
	sinkPtr := uint64(sinkBuf.Ptr())
	slotPtrs := make([]uint64, slots)
	for i := 0; i < slots; i++ {
		slotPtrs[i] = basePtr + uint64(int64(i)*elemBytes)
	}

	startEv, err := dev.NewEvent()
	if err != nil {
		t.Fatalf("NewEvent(start): %v", err)
	}
	t.Cleanup(func() { _ = startEv.Close() })
	endEv, err := dev.NewEvent()
	if err != nil {
		t.Fatalf("NewEvent(end): %v", err)
	}
	t.Cleanup(func() { _ = endEv.Close() })

	grid := [3]uint32{1024, 1, 1}
	block := [3]uint32{256, 1, 1}
	nArg := numUint4

	launchSlot := func(ptr uint64) error {
		args := []unsafe.Pointer{
			unsafe.Pointer(&ptr),
			unsafe.Pointer(&sinkPtr),
			unsafe.Pointer(&nArg),
		}
		return stream.WithHandle(func(raw driver.Stream) error {
			return fn.Launch(grid, block, 0, raw, args)
		})
	}

	// Warmup across the full cold ring once to initialize pages and context.
	for i := 0; i < slots; i++ {
		if err := launchSlot(slotPtrs[i]); err != nil {
			t.Fatalf("cold warmup launch %d: %v", i, err)
		}
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("cold warmup Synchronize: %v", err)
	}

	// (a) Cold ring rotation: rotate through all 32 distinct 16 MiB buffers.
	coldSamplesNs := make([]float64, timedRounds)
	for r := 0; r < timedRounds; r++ {
		if err := startEv.Record(stream); err != nil {
			t.Fatalf("startEv.Record: %v", err)
		}
		for i := 0; i < slots; i++ {
			if err := launchSlot(slotPtrs[i]); err != nil {
				t.Fatalf("cold launch r=%d i=%d: %v", r, i, err)
			}
		}
		if err := endEv.Record(stream); err != nil {
			t.Fatalf("endEv.Record: %v", err)
		}
		if err := endEv.Synchronize(ctx); err != nil {
			t.Fatalf("endEv.Synchronize: %v", err)
		}
		dur, err := endEv.ElapsedSince(startEv)
		if err != nil {
			t.Fatalf("ElapsedSince: %v", err)
		}
		coldSamplesNs[r] = float64(dur.Nanoseconds()) / float64(slots)
	}
	slices.Sort(coldSamplesNs)
	coldMedianNs := coldSamplesNs[timedRounds/2]

	coldRes, coldErr := model.CheckColdBenchmark(cudaroofline.ColdCheckInput{
		Name:              "roof_read_uint4_cold32",
		BytesPerIter:      elemBytes,
		DistinctBuffers:   slots,
		WorkingSetBytes:   totalBytes,
		DurationPerIterNs: coldMedianNs,
	})
	t.Logf("COLD RING: %s (err=%v)", coldRes.Format, coldErr)
	if coldErr != nil {
		t.Fatalf("CheckColdBenchmark on cold 32-buffer ring failed: %v", coldErr)
	}
	if coldRes.BandwidthFraction < 0.50 || coldRes.BandwidthFraction > 1.00 {
		t.Fatalf("cold ring BandwidthFraction = %.4f (%.1f GB/s vs %.1f GB/s ceiling), want in [0.50, 1.00]",
			coldRes.BandwidthFraction, coldRes.AchievedGBps, coldRes.CeilingGBps)
	}

	// (b) Control: Warm single-buffer reuse.
	// Prime slot 0 in L2 cache with 4 back-to-back launches, then time 32 launches
	// reusing only slot 0 (16 MiB).
	for i := 0; i < 4; i++ {
		if err := launchSlot(slotPtrs[0]); err != nil {
			t.Fatalf("warm prime launch %d: %v", i, err)
		}
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("warm prime Synchronize: %v", err)
	}

	warmSamplesNs := make([]float64, timedRounds)
	for r := 0; r < timedRounds; r++ {
		if err := startEv.Record(stream); err != nil {
			t.Fatalf("warm startEv.Record: %v", err)
		}
		for i := 0; i < slots; i++ {
			if err := launchSlot(slotPtrs[0]); err != nil {
				t.Fatalf("warm launch r=%d i=%d: %v", r, i, err)
			}
		}
		if err := endEv.Record(stream); err != nil {
			t.Fatalf("warm endEv.Record: %v", err)
		}
		if err := endEv.Synchronize(ctx); err != nil {
			t.Fatalf("warm endEv.Synchronize: %v", err)
		}
		dur, err := endEv.ElapsedSince(startEv)
		if err != nil {
			t.Fatalf("warm ElapsedSince: %v", err)
		}
		warmSamplesNs[r] = float64(dur.Nanoseconds()) / float64(slots)
	}
	slices.Sort(warmSamplesNs)
	warmMedianNs := warmSamplesNs[timedRounds/2]

	// (b1) Honest single-buffer declaration: must fail with ErrWarmBufferReuse,
	// and because 16 MiB fits in L2 cache, warm bandwidth exceeds DRAM ceiling
	// triggering ErrAboveCeiling as well.
	warmHonestRes, warmHonestErr := model.CheckColdBenchmark(cudaroofline.ColdCheckInput{
		Name:              "roof_read_uint4_warm1_honest",
		BytesPerIter:      elemBytes,
		DistinctBuffers:   1,
		WorkingSetBytes:   elemBytes,
		DurationPerIterNs: warmMedianNs,
	})
	t.Logf("WARM SINGLE-BUF (honest): %s (err=%v)", warmHonestRes.Format, warmHonestErr)
	if !errors.Is(warmHonestErr, cudaroofline.ErrWarmBufferReuse) {
		t.Fatalf("warm single-buffer check err = %v, want ErrWarmBufferReuse", warmHonestErr)
	}

	// (b2) Dishonest declaration claiming 32 buffers / 512 MiB working set while
	// timing the warm L2 buffer: must still fail with ErrAboveCeiling when L2
	// bandwidth exceeds the DRAM ceiling (always true on NVIDIA L4's 48 MiB L2).
	warmDishonestRes, warmDishonestErr := model.CheckColdBenchmark(cudaroofline.ColdCheckInput{
		Name:              "roof_read_uint4_warm1_dishonest",
		BytesPerIter:      elemBytes,
		DistinctBuffers:   slots,
		WorkingSetBytes:   totalBytes,
		DurationPerIterNs: warmMedianNs,
	})
	t.Logf("WARM SINGLE-BUF (dishonest 512 MiB claim): %s (err=%v)", warmDishonestRes.Format, warmDishonestErr)
	if strings.Contains(strings.ToLower(devName), "l4") || warmHonestRes.AchievedGBps > warmHonestRes.CeilingGBps {
		if !errors.Is(warmHonestErr, cudaroofline.ErrAboveCeiling) {
			t.Fatalf("warm L2 single-buffer honest check on %s (%.1f GB/s vs %.1f GB/s ceiling) did not return ErrAboveCeiling: %v",
				devName, warmHonestRes.AchievedGBps, warmHonestRes.CeilingGBps, warmHonestErr)
		}
		if !errors.Is(warmDishonestErr, cudaroofline.ErrAboveCeiling) {
			t.Fatalf("warm L2 single-buffer dishonest check on %s (%.1f GB/s vs %.1f GB/s ceiling) did not return ErrAboveCeiling: %v",
				devName, warmDishonestRes.AchievedGBps, warmDishonestRes.CeilingGBps, warmDishonestErr)
		}
	}

	plantedWarm := 0
	if errors.Is(warmHonestErr, cudaroofline.ErrWarmBufferReuse) {
		plantedWarm = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "CheckColdBenchmark warm single-buffer reuse", Rejected: warmHonestErr != nil, Ran: true},
		cudaliveness.Planted{Site: "warm single-buffer reuse detected", Reported: plantedWarm, Ran: true},
	); err != nil {
		t.Fatalf("cudaliveness.Assert: %v", err)
	}
}
