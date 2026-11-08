package iket_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestIKETInstrumentationOverheadHost(t *testing.T) {
	// 1. Construct N=32 synthetic ABBA blocks where traced is consistently ~2,400 ns
	// slower on a ~60,000 ns baseline (~4.0% overhead), plus N=32 untraced-vs-untraced
	// A/A control blocks at the 32 ns %globaltimer tick noise floor.
	const nPairs = 32
	abba := make([]iket.ABBASpanBlock, nPairs)
	control := make([]iket.ABBASpanBlock, nPairs)
	for i := range nPairs {
		drift := uint64(i * 16)
		base1 := uint64(60_000) + drift
		base2 := uint64(60_000) + drift + 48
		abba[i] = iket.ABBASpanBlock{
			Untraced1: base1,
			Traced1:   base1 + 16 + 2400,
			Traced2:   base1 + 32 + 2400,
			Untraced2: base2,
		}
		if i%2 == 0 {
			control[i] = iket.ABBASpanBlock{
				Untraced1: base1,
				Traced1:   base1 + 32,
				Traced2:   base1 + 32,
				Untraced2: base1,
			}
		} else {
			control[i] = iket.ABBASpanBlock{
				Untraced1: base1 + 32,
				Traced1:   base1,
				Traced2:   base1,
				Untraced2: base1 + 32,
			}
		}
	}

	rep, err := iket.MeasureIKETInstrumentationOverhead(abba, control)
	if err != nil {
		t.Fatalf("MeasureIKETInstrumentationOverhead: %v", err)
	}
	if rep.Pairs != nPairs || rep.ControlPairs != nPairs {
		t.Fatalf("Pairs=%d ControlPairs=%d, want %d and %d", rep.Pairs, rep.ControlPairs, nPairs, nPairs)
	}
	if rep.MedianDeltaNs != 2400 {
		t.Fatalf("MedianDeltaNs = %v, want 2400", rep.MedianDeltaNs)
	}
	if rep.TracedSlower != nPairs || rep.TracedFaster != 0 || rep.Ties != 0 {
		t.Fatalf("wins/losses/ties = (%d, %d, %d), want (%d, 0, 0)",
			rep.TracedSlower, rep.TracedFaster, rep.Ties, nPairs)
	}
	wantP := math.Ldexp(2.0, -nPairs)
	if math.Abs(rep.SignPValue-wantP) > 1e-15 {
		t.Fatalf("SignPValue = %g, want %g", rep.SignPValue, wantP)
	}
	if rep.OverheadPct < 3.8 || rep.OverheadPct > 4.2 {
		t.Fatalf("OverheadPct = %.3f%%, want ~4.0%%", rep.OverheadPct)
	}
	if rep.NoiseFloorDeltaNs != 0 || math.Abs(rep.NoiseFloorPct) > 0.01 {
		t.Fatalf("NoiseFloorDeltaNs=%v NoiseFloorPct=%v, want 0 and ~0", rep.NoiseFloorDeltaNs, rep.NoiseFloorPct)
	}
	if rep.ControlSignPValue < 0.99 {
		t.Fatalf("ControlSignPValue = %v, want 1.0 for balanced A/A control", rep.ControlSignPValue)
	}

	// 2. Validation and refusal controls.
	if _, err := iket.ComputeABBAOverhead(nil); err == nil {
		t.Fatal("expected error for empty ABBA block slice")
	}
	_, zeroErr := iket.ComputeABBAOverhead([]iket.ABBASpanBlock{
		{Untraced1: 1000, Traced1: 0, Traced2: 1000, Untraced2: 1000},
	})
	if zeroErr == nil {
		t.Fatal("expected error for zero span sample")
	}
}

func TestNativeIKETInstrumentationOverhead(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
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

__device__ void run_workload(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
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
extern "C" __global__ void iket_overhead_traced_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_workload(prof, span_out, stage_cycles, iters, sink);
}
`
	untracedSrc := "#define CUDAPROFILE_DISABLE 1\n" + iket.Header + "\n" + reg.HeaderDefines("ID_") + kernelBody + `
extern "C" __global__ void iket_overhead_untraced_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_workload(prof, span_out, stage_cycles, iters, sink);
}
`

	tracedCM := compileNativeModule(t, ctx, dev, "iket_overhead_traced.cu", tracedSrc)
	tracedMod, err := tracedCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule traced: %v", err)
	}
	defer func() { _ = tracedMod.Close() }()
	tracedFn, err := tracedMod.Function("iket_overhead_traced_kernel")
	if err != nil {
		t.Fatalf("Function traced: %v", err)
	}

	untracedCM := compileNativeModule(t, ctx, dev, "iket_overhead_untraced.cu", untracedSrc)
	untracedMod, err := untracedCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule untraced: %v", err)
	}
	defer func() { _ = untracedMod.Close() }()
	untracedFn, err := untracedMod.Function("iket_overhead_untraced_kernel")
	if err != nil {
		t.Fatalf("Function untraced: %v", err)
	}

	grid := [3]int{1, 1, 1}
	block := [3]int{128, 1, 1} // 4 warps per CTA
	cfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 4096,
	}
	zeroBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	hostBuf := make([]byte, len(zeroBuf))
	dBuf, err := cudamem.Alloc[byte](dev, len(zeroBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Free() }()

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

	pBuf := uint64(dBuf.Ptr())
	pSpan := uint64(dSpan.Ptr())
	pSink := uint64(dSink.Ptr())
	stageCycles := uint64(8_000)
	iters := int32(4) // 4 iterations x 4 stages = 16 ranges (32 push/pop events) per warp
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
		unsafe.Pointer(&pSpan),
		unsafe.Pointer(&stageCycles),
		unsafe.Pointer(&iters),
		unsafe.Pointer(&pSink),
	}

	if err := dBuf.CopyFromHost(zeroBuf); err != nil {
		t.Fatalf("CopyFromHost zeroBuf: %v", err)
	}

	runOnce := func(traced bool) uint64 {
		fn := untracedFn
		if traced {
			fn = tracedFn
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{128, 1, 1}, 0, raw, args)
		}); err != nil {
			t.Fatalf("Launch(traced=%v): %v", traced, err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize(traced=%v): %v", traced, err)
		}
		var span [1]uint64
		if err := dSpan.CopyToHost(span[:]); err != nil {
			t.Fatalf("CopyToHost span: %v", err)
		}
		return span[0]
	}

	// Warmup both kernels.
	for range 8 {
		_ = runOnce(false)
		_ = runOnce(true)
	}

	// Reset once to verify single-launch Decode (4 warps x 16 ranges = 64 ranges),
	// then warm segment metadata once so ABBA measures steady-state tracing.
	if err := dBuf.CopyFromHost(zeroBuf); err != nil {
		t.Fatalf("CopyFromHost zeroBuf: %v", err)
	}
	_ = runOnce(true)
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_overhead_traced_kernel",
		Grid:       grid,
		Block:      block,
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if len(it.Launches[0].Ranges) != 64 || len(it.Launches[0].WarpLifetimes) != 4 {
		t.Fatalf("Decode ranges=%d warpLifetimes=%d, want 64 and 4",
			len(it.Launches[0].Ranges), len(it.Launches[0].WarpLifetimes))
	}
	if err := dBuf.CopyFromHost(zeroBuf); err != nil {
		t.Fatalf("CopyFromHost zeroBuf before ABBA: %v", err)
	}
	_ = runOnce(true)

	const nPairs = 32
	abba := make([]iket.ABBASpanBlock, nPairs)
	control := make([]iket.ABBASpanBlock, nPairs)
	for i := range nPairs {
		abba[i] = iket.ABBASpanBlock{
			Untraced1: runOnce(false),
			Traced1:   runOnce(true),
			Traced2:   runOnce(true),
			Untraced2: runOnce(false),
		}
		control[i] = iket.ABBASpanBlock{
			Untraced1: runOnce(false),
			Traced1:   runOnce(false),
			Traced2:   runOnce(false),
			Untraced2: runOnce(false),
		}
	}

	rep, err := iket.MeasureIKETInstrumentationOverhead(abba, control)
	if err != nil {
		t.Fatalf("MeasureIKETInstrumentationOverhead: %v", err)
	}

	_, refusedErr := iket.ComputeABBAOverhead(nil)
	plantedBlocks := []iket.ABBASpanBlock{
		{Untraced1: 10_000, Traced1: 20_000, Traced2: 20_000, Untraced2: 10_000},
	}
	plantedSum, err := iket.ComputeABBAOverhead(plantedBlocks)
	if err != nil {
		t.Fatal(err)
	}
	plantedCaught := 0
	if plantedSum.MedianDeltaNs == 10_000 && plantedSum.TracedSlower == 1 {
		plantedCaught = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "ComputeABBAOverhead(nil)", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "ComputeABBAOverhead +100% synthetic span", Reported: plantedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}

	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("Native IKET instrumentation overhead on %s (sm_%d%d): N=%d untraced_median=%.1fns traced_median=%.1fns delta_median=%.1fns (%.2f%%, %.1fns/range, %.1fns/range/warp) wins=%d losses=%d ties=%d sign_p=%.4g | AA_control: N=%d noise_floor_delta=%.1fns (%.2f%%) control_sign_p=%.4g",
		fmt.Sprint(devName), maj, minCC,
		rep.Pairs, rep.MedianUntracedNs, rep.MedianTracedNs, rep.MedianDeltaNs, rep.OverheadPct,
		rep.MedianDeltaNs/16.0, rep.MedianDeltaNs/64.0, rep.TracedSlower, rep.TracedFaster, rep.Ties, rep.SignPValue,
		rep.ControlPairs, rep.NoiseFloorDeltaNs, rep.NoiseFloorPct, rep.ControlSignPValue)
}
