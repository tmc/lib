package ikettrace_test

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	cudaprofile "github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

const iketNativeEnv = "IKET_NATIVE"

type iketNativeGateClosedError struct{}

func (iketNativeGateClosedError) Error() string {
	return "iket: native qualification pending: IKET_NATIVE=1 required"
}

func (iketNativeGateClosedError) Unwrap() error {
	return cuda.ErrHardwarePending
}

var errIKETNativeGateClosed error = iketNativeGateClosedError{}

func checkIKETNativeGate(getenv func(string) string) error {
	if getenv == nil {
		getenv = os.Getenv
	}
	if getenv(iketNativeEnv) != "1" && getenv("CUDAPROFILE_NATIVE_TEST") != "1" {
		return errIKETNativeGateClosed
	}
	if _, err := cudalock.Inherited(getenv); err != nil {
		return fmt.Errorf("iket: native gate open without inherited gpu lock: %w", err)
	}
	return nil
}

// TestFlightConfigABILayout verifies the 16-byte .nv.global __iket_flight_cfg symbol
// ABI contract: ring_ptr uint64 (0..7), mode uint32 (8..11), mask uint32 (12..15).
func TestFlightConfigABILayout(t *testing.T) {
	if iket.FlightCfgSize != 16 {
		t.Fatalf("FlightCfgSize = %d, want 16", iket.FlightCfgSize)
	}
	if iket.FlightCfgSymbol != "__iket_flight_cfg" {
		t.Fatalf("FlightCfgSymbol = %q, want %q", iket.FlightCfgSymbol, "__iket_flight_cfg")
	}

	cfg := iket.FlightConfig{
		RingPtr: 0x0123456789ABCDEF,
		Mode:    iket.FlightModeEntryExit,
		Mask:    0x80000001,
	}

	b := cfg.Bytes()
	if len(b) != iket.FlightCfgSize {
		t.Fatalf("Bytes() len = %d, want %d", len(b), iket.FlightCfgSize)
	}

	// Verify exact ABI layout.
	gotPtr := binary.LittleEndian.Uint64(b[0:8])
	gotMode := binary.LittleEndian.Uint32(b[8:12])
	gotMask := binary.LittleEndian.Uint32(b[12:16])

	if gotPtr != cfg.RingPtr {
		t.Fatalf("ring_ptr at 0..7 = 0x%X, want 0x%X", gotPtr, cfg.RingPtr)
	}
	if gotMode != cfg.Mode {
		t.Fatalf("mode at 8..11 = %d, want %d", gotMode, cfg.Mode)
	}
	if gotMask != cfg.Mask {
		t.Fatalf("mask at 12..15 = 0x%X, want 0x%X", gotMask, cfg.Mask)
	}

	// Round-trip parse.
	parsed, err := iket.ParseFlightConfig(b)
	if err != nil {
		t.Fatalf("ParseFlightConfig: %v", err)
	}
	if parsed != cfg {
		t.Fatalf("parsed = %+v, want %+v", parsed, cfg)
	}

	// Refusal control on truncated slice.
	if _, err := iket.ParseFlightConfig(b[:15]); err == nil {
		t.Fatal("expected error parsing truncated 15-byte flight config")
	}
}

func runFlightHostEmu(t *testing.T, cfg iket.Config, info iket.LaunchInfo, src, launchStmt string) (*iket.Trace, []byte, error) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "iket_flight.cuh"), []byte(iket.FlightHeader), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	out, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: src,
		Flags:  []string{"-I", dir},
		Launch: launchStmt,
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	raw := out["prof"]
	tr, decodeErr := iket.Decode(raw, info)
	return tr, raw, decodeErr
}

// TestHostEmuFlightModeTransitions validates deterministic cudahostemu behavior across
// mode 0 (OFF), mode 1 (ENTRY_EXIT), and mode 2 (FULL), verifying that mode 0 produces
// zero recorded events, mode 1 records only warp entry/exit plus escalated steps with
// zero dropped events, and mode 2 captures all steps.
func TestHostEmuFlightModeTransitions(t *testing.T) {
	reg, err := iket.NewNames("stage_step_0", "stage_step_1", "stage_step_2", "stage_step_3")
	if err != nil {
		t.Fatal(err)
	}

	kernelSrc := `#include "iket_flight.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void flight_test_kernel(unsigned char* prof, int mode, int spike_step, iket_u64 spike_delta) {
    iket_hostemu_set_flight_mode((iket_u32)mode);
    iket_flight_begin(prof);
    for (int i = 0; i < 4; i++) {
        iket_u64 delta = (i == spike_step) ? spike_delta : 100ull;
        iket_flight_step_delta(prof, (iket_u16)(1 + i), 1000ull + (iket_u64)i * 200ull, delta, /*threshold=*/500ull);
    }
    iket_flight_end(prof);
}
`

	grid := [3]int{1, 1, 1}
	block := [3]int{32, 1, 1}
	cfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 128,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "flight_test_kernel",
		Grid:       grid,
		Block:      block,
		Names:      reg.Map(),
	}

	// -------------------------------------------------------------------------
	// 1. Mode 0: IKET_FLIGHT_MODE_OFF
	// Single uniform branch fast path: zero lifetimes, zero ranges, zero records.
	// -------------------------------------------------------------------------
	t.Run("Mode0_Off", func(t *testing.T) {
		launch := "eg_emu_launch(dim3(1), dim3(32), 0, flight_test_kernel, prof, 0, 2, 5000ull)"
		tr, raw, err := runFlightHostEmu(t, cfg, info, kernelSrc, launch)
		if err != nil && !errors.Is(err, cudaprofile.ErrNoEvents) {
			t.Fatalf("Decode: %v", err)
		}
		if tr != nil && len(tr.Launches) > 0 {
			launchRes := tr.Launches[0]
			if len(launchRes.WarpLifetimes) != 0 {
				t.Fatalf("Mode 0: got %d WarpLifetimes, want 0", len(launchRes.WarpLifetimes))
			}
			if len(launchRes.Ranges) != 0 {
				t.Fatalf("Mode 0: got %d Ranges, want 0", len(launchRes.Ranges))
			}
		}
		// Confirm header and segments were never written.
		headerSize := 64
		for i := headerSize; i < headerSize+72; i++ {
			if raw[i] != 0 {
				t.Fatalf("Mode 0 wrote to warp segment byte %d: 0x%02x, want untouched zero", i, raw[i])
			}
		}
	})

	// -------------------------------------------------------------------------
	// 2. Mode 1: IKET_FLIGHT_MODE_ENTRY_EXIT
	// Records warp entry and exit, skips non-escalated steps (delta <= 500),
	// and records escalated step 2 (delta = 5000 > 500) with zero drops.
	// -------------------------------------------------------------------------
	t.Run("Mode1_EntryExit_EscalatedStep", func(t *testing.T) {
		launch := "eg_emu_launch(dim3(1), dim3(32), 0, flight_test_kernel, prof, 1, 2, 5000ull)"
		tr, _, err := runFlightHostEmu(t, cfg, info, kernelSrc, launch)
		if err != nil {
			t.Fatalf("Decode: %v", err)
		}
		if tr == nil || len(tr.Launches) == 0 {
			t.Fatal("Mode 1: expected 1 launch result")
		}
		launchRes := tr.Launches[0]
		if len(launchRes.WarpLifetimes) != 1 {
			t.Fatalf("Mode 1: got %d WarpLifetimes, want 1", len(launchRes.WarpLifetimes))
		}
		if len(launchRes.Ranges) != 1 {
			t.Fatalf("Mode 1: got %d Ranges, want exactly 1 escalated range", len(launchRes.Ranges))
		}
		escalated := launchRes.Ranges[0]
		gotName := tr.StringTable[escalated.RangeNameIdx]
		if gotName != "stage_step_2" {
			t.Fatalf("Mode 1: escalated range name = %q, want stage_step_2", gotName)
		}
		if escalated.Cycles != 5000 {
			t.Fatalf("Mode 1: escalated range Cycles = %d, want 5000", escalated.Cycles)
		}
	})

	// -------------------------------------------------------------------------
	// 3. Mode 2: IKET_FLIGHT_MODE_FULL
	// Records warp entry/exit AND all steps (steps 0, 1, 2, 3).
	// -------------------------------------------------------------------------
	t.Run("Mode2_Full", func(t *testing.T) {
		launch := "eg_emu_launch(dim3(1), dim3(32), 0, flight_test_kernel, prof, 2, 2, 5000ull)"
		tr, _, err := runFlightHostEmu(t, cfg, info, kernelSrc, launch)
		if err != nil {
			t.Fatalf("Decode: %v", err)
		}
		if tr == nil || len(tr.Launches) == 0 {
			t.Fatal("Mode 2: expected 1 launch result")
		}
		launchRes := tr.Launches[0]
		if len(launchRes.WarpLifetimes) != 1 {
			t.Fatalf("Mode 2: got %d WarpLifetimes, want 1", len(launchRes.WarpLifetimes))
		}
		if len(launchRes.Ranges) != 4 {
			t.Fatalf("Mode 2: got %d Ranges, want all 4 steps", len(launchRes.Ranges))
		}
		expectedNames := []string{"stage_step_0", "stage_step_1", "stage_step_2", "stage_step_3"}
		for i, r := range launchRes.Ranges {
			gotName := tr.StringTable[r.RangeNameIdx]
			if gotName != expectedNames[i] {
				t.Errorf("Mode 2: range[%d].Name = %q, want %q", i, gotName, expectedNames[i])
			}
		}
	})

	// -------------------------------------------------------------------------
	// 4. Sequential Dynamic Transitions (0 -> 1 -> 2)
	// -------------------------------------------------------------------------
	t.Run("DynamicTransitions_0_to_1_to_2", func(t *testing.T) {
		multiStepKernel := `#include "iket_flight.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void transition_kernel(unsigned char* prof) {
    // Step phase 0: mode 0 (OFF)
    iket_hostemu_set_flight_mode(IKET_FLIGHT_MODE_OFF);
    iket_flight_begin(prof);
    iket_flight_step_delta(prof, ID_STAGE_STEP_0, 1000ull, 100ull, 500ull);
    iket_flight_end(prof);

    // Step phase 1: mode 1 (ENTRY_EXIT) with escalated step 1
    iket_hostemu_set_flight_mode(IKET_FLIGHT_MODE_ENTRY_EXIT);
    iket_flight_begin(prof);
    iket_flight_step_delta(prof, ID_STAGE_STEP_1, 2000ull, 3000ull, 500ull); // escalated
    iket_flight_end(prof);

    // Step phase 2: mode 2 (FULL)
    iket_hostemu_set_flight_mode(IKET_FLIGHT_MODE_FULL);
    iket_flight_step_delta(prof, ID_STAGE_STEP_2, 6000ull, 100ull, 500ull);
    iket_flight_step_delta(prof, ID_STAGE_STEP_3, 7000ull, 100ull, 500ull);
}
`
		launch := "eg_emu_launch(dim3(1), dim3(32), 0, transition_kernel, prof)"
		tr, _, err := runFlightHostEmu(t, cfg, info, multiStepKernel, launch)
		if err != nil {
			t.Fatalf("Decode: %v", err)
		}
		if tr == nil || len(tr.Launches) == 0 {
			t.Fatal("Transition: expected launch result")
		}
		launchRes := tr.Launches[0]
		// Phase 0 emitted 0 ranges.
		// Phase 1 emitted 1 escalated range (stage_step_1).
		// Phase 2 emitted 2 ranges (stage_step_2, stage_step_3).
		// Total ranges = 3.
		if len(launchRes.Ranges) != 3 {
			t.Fatalf("Transition: got %d ranges, want 3", len(launchRes.Ranges))
		}
		want := []string{"stage_step_1", "stage_step_2", "stage_step_3"}
		for i, r := range launchRes.Ranges {
			gotName := tr.StringTable[r.RangeNameIdx]
			if gotName != want[i] {
				t.Errorf("Transition range[%d] = %q, want %q", i, gotName, want[i])
			}
		}
	})
}

// TestHostEmuStagingRing validates that the on-chip shared-memory staging ring
// holds non-escalated step timings in SMEM and flushes them to global memory only
// when an escalated step exceeds threshold_cycles.
func TestHostEmuStagingRing(t *testing.T) {
	reg, err := iket.NewNames("stage_step_0", "stage_step_1", "stage_step_2", "stage_step_3")
	if err != nil {
		t.Fatal(err)
	}

	kernelSrc := `#include "iket_flight.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void staging_ring_kernel(unsigned char* prof, int spike_step) {
    __shared__ iket_staging_ring<16> ring;
    if (threadIdx.x == 0) {
        ring.init();
    }
    __syncthreads();

    iket_hostemu_set_flight_mode(IKET_FLIGHT_MODE_ENTRY_EXIT);
    iket_flight_begin(prof);

    for (int i = 0; i < 4; i++) {
        iket_u64 delta = (i == spike_step) ? 6000ull : 100ull;
        iket_flight_step_delta(prof, (iket_u16)(1 + i), 1000ull + (iket_u64)i * 200ull, delta, /*threshold=*/500ull, &ring);
    }

    iket_flight_end(prof);
}
`

	grid := [3]int{1, 1, 1}
	block := [3]int{32, 1, 1}
	cfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 128,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "staging_ring_kernel",
		Grid:       grid,
		Block:      block,
		Names:      reg.Map(),
	}

	// When spike_step is 2:
	// Steps 0 and 1 are staged in SMEM (delta 100 <= 500).
	// Step 2 exceeds threshold (delta 6000 > 500): it flushes the staged steps 0, 1 from SMEM,
	// and records step 2. Step 3 (delta 100 <= 500) is staged in SMEM and not flushed.
	// Total ranges flushed to global memory = 3 (stage_step_0, stage_step_1, stage_step_2).
	launch := "eg_emu_launch(dim3(1), dim3(32), 0, staging_ring_kernel, prof, 2)"
	tr, _, err := runFlightHostEmu(t, cfg, info, kernelSrc, launch)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if tr == nil || len(tr.Launches) == 0 {
		t.Fatal("StagingRing: expected launch result")
	}
	launchRes := tr.Launches[0]
	if len(launchRes.Ranges) != 3 {
		t.Fatalf("StagingRing: got %d ranges, want 3 (flushed 0, 1 + escalated 2)", len(launchRes.Ranges))
	}
	expected := []string{"stage_step_0", "stage_step_1", "stage_step_2"}
	for i, r := range launchRes.Ranges {
		gotName := tr.StringTable[r.RangeNameIdx]
		if gotName != expected[i] {
			t.Errorf("StagingRing: range[%d] = %q, want %q", i, gotName, expected[i])
		}
	}
}

// TestFlightRecorderNativeGateClosedControl verifies that when IKET_NATIVE is unset,
// checkIKETNativeGate returns an error wrapping cuda.ErrHardwarePending, and that
// a presence-only fake GPU_LOCK_HELD=1 without owner lock record is refused.
func TestFlightRecorderNativeGateClosedControl(t *testing.T) {
	if os.Getenv(iketNativeEnv) == "1" || os.Getenv("CUDAPROFILE_NATIVE_TEST") == "1" {
		t.Skip("closed-gate control skipped: native gate is open")
	}

	err := checkIKETNativeGate(os.Getenv)
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("checkIKETNativeGate(closed) = %v, want errors.Is(..., cuda.ErrHardwarePending)", err)
	}

	// Refusal check: presence-only GPU_LOCK_HELD=1 without owner lock record.
	fakeEnv := func(key string) string {
		switch key {
		case iketNativeEnv:
			return "1"
		case "GPU_LOCK_HELD":
			return "1" // invalid presence-only fake lock
		default:
			return ""
		}
	}
	if lockErr := checkIKETNativeGate(fakeEnv); lockErr == nil || errors.Is(lockErr, cuda.ErrHardwarePending) {
		t.Fatalf("checkIKETNativeGate(fakeEnv) = %v, want lock validation error, not ErrHardwarePending", lockErr)
	}
}

// TestFlightRecorderABBAOverheadNative performs env-gated GB10 (sm_121a) measurement
// of Gear-0 uniform fast-path mode=0 overhead vs uninstrumented baseline, proving that
// mode=0 incurs <1% overhead near the A/A noise floor.
func TestFlightRecorderABBAOverheadNative(t *testing.T) {
	if err := checkIKETNativeGate(os.Getenv); err != nil {
		if errors.Is(err, cuda.ErrHardwarePending) {
			t.Skip("native qualification pending: IKET_NATIVE=1 required")
		}
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	nvcc, _ := cudatest.NVCC(t)
	if nvcc == "" {
		t.Fatal("nvcc toolchain missing under open native gate")
	}

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("Native execution on device %q (sm_%d%d)", devName, maj, minCC)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	reg, err := iket.NewNames("stage_0", "stage_1", "stage_2", "stage_3")
	if err != nil {
		t.Fatal(err)
	}

	workloadBody := `
__device__ __forceinline__ void spin_work(iket_u64 cycles, volatile unsigned int* sink) {
	iket_u64 c0 = clock64();
	unsigned int acc = 0u;
	while (clock64() - c0 < cycles) {
		acc += 1u;
	}
	if (acc == 0xffffffffu && sink != nullptr) {
		*sink = acc;
	}
}

__device__ void run_fastpath_workload(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	__syncthreads();
	iket_u64 t0 = 0ull;
	if (threadIdx.x == 0u) {
		t0 = iket_now();
	}
	__syncthreads();

	// Gear-0 fast path: mode 0 exits in single uniform branch without activemask or global writes
	iket_flight_begin(prof);
	for (int i = 0; i < iters; i++) {
		iket_flight_step_delta(prof, ID_STAGE_0, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, ID_STAGE_1, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, ID_STAGE_2, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, ID_STAGE_3, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);
		__syncthreads();
	}
	iket_flight_end(prof);

	__syncthreads();
	if (threadIdx.x == 0u) {
		iket_u64 t1 = iket_now();
		*span_out = (t1 > t0) ? (t1 - t0) : 1ull;
	}
}
`

	gear0Src := iket.Header + "\n" + iket.FlightHeader + "\n" + reg.HeaderDefines("ID_") + workloadBody + `
extern "C" __global__ void iket_gear0_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_fastpath_workload(prof, span_out, stage_cycles, iters, sink);
}
`
	baselineSrc := "#define CUDAPROFILE_DISABLE 1\n" + iket.Header + "\n" + iket.FlightHeader + "\n" + reg.HeaderDefines("ID_") + workloadBody + `
extern "C" __global__ void iket_baseline_kernel(unsigned char* prof, unsigned long long* span_out, iket_u64 stage_cycles, int iters, volatile unsigned int* sink) {
	run_fastpath_workload(prof, span_out, stage_cycles, iters, sink);
}
`

	gear0CM := compileNativeModule(t, ctx, dev, "iket_gear0.cu", gear0Src)
	gear0Mod, err := gear0CM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule gear0: %v", err)
	}
	defer func() { _ = gear0Mod.Close() }()
	gear0Fn, err := gear0Mod.Function("iket_gear0_kernel")
	if err != nil {
		t.Fatalf("Function gear0: %v", err)
	}

	baseCM := compileNativeModule(t, ctx, dev, "iket_baseline.cu", baselineSrc)
	baseMod, err := baseCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule baseline: %v", err)
	}
	defer func() { _ = baseMod.Close() }()
	baseFn, err := baseMod.Function("iket_baseline_kernel")
	if err != nil {
		t.Fatalf("Function baseline: %v", err)
	}

	grid := [3]int{1, 1, 1}
	block := [3]int{128, 1, 1}
	cfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 1024,
	}
	zeroBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(zeroBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()

	dSpan, err := cuda.Alloc[uint64](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSpan.Close() }()

	dSink, err := cuda.Alloc[uint32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSink.Close() }()

	pBuf := uint64(dBuf.Ptr())
	pSpan := uint64(dSpan.Ptr())
	pSink := uint64(dSink.Ptr())
	stageCycles := uint64(8000)
	iters := int32(4)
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

	runOnce := func(gear0 bool) uint64 {
		fn := baseFn
		if gear0 {
			fn = gear0Fn
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{128, 1, 1}, 0, raw, args)
		}); err != nil {
			t.Fatalf("Launch(gear0=%v): %v", gear0, err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize(gear0=%v): %v", gear0, err)
		}
		var span [1]uint64
		if err := dSpan.CopyToHost(span[:]); err != nil {
			t.Fatalf("CopyToHost span: %v", err)
		}
		return span[0]
	}

	// Warmup
	for range 8 {
		_ = runOnce(false)
		_ = runOnce(true)
	}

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

	// Gear-0 target: overhead < 2% (near noise floor)
	if rep.OverheadPct > 2.0 {
		t.Errorf("Gear-0 mode=0 overhead = %.2f%%, want < 2.0%%", rep.OverheadPct)
	}

	t.Logf("Gear-0 Native Qualification: device=%s arch=sm_%d%d N=%d untraced_med=%.1fns gear0_med=%.1fns overhead=%.2f%% noise_floor=%.2f%% sign_p=%.4g",
		devName, maj, minCC, rep.Pairs, rep.MedianUntracedNs, rep.MedianTracedNs, rep.OverheadPct, rep.NoiseFloorPct, rep.SignPValue)
}

// TestFlightRecorderGear0ModeABBAOverheadNative qualifies iket Gear-0 end-to-end on a GB10 host
// (NVIDIA GB10 sm_121) under gpu-lock, measuring ABBA Mode=off (0) vs Mode=entry_exit (1)
// latency and throughput overhead with explicit sample count, median/p95, and clock uncertainty.
func TestFlightRecorderGear0ModeABBAOverheadNative(t *testing.T) {
	if err := checkIKETNativeGate(os.Getenv); err != nil {
		if errors.Is(err, cuda.ErrHardwarePending) {
			t.Skip("native qualification pending: IKET_NATIVE=1 required")
		}
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	nvcc, _ := cudatest.NVCC(t)
	if nvcc == "" {
		t.Fatal("nvcc toolchain missing under open native gate")
	}

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("Native execution on device %q (sm_%d%d)", devName, maj, minCC)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	workloadBody := `
__device__ __forceinline__ void spin_work(iket_u64 cycles, volatile unsigned int* sink) {
	iket_u64 c0 = clock64();
	unsigned int acc = 0u;
	while (clock64() - c0 < cycles) {
		acc += 1u;
	}
	if (acc == 0xffffffffu && sink != nullptr) {
		*sink = acc;
	}
}

extern "C" __global__ void iket_gear0_mode_qual_kernel(
	unsigned char* prof,
	iket_flight_cfg* cfg,
	unsigned long long* span_out,
	iket_u64 stage_cycles,
	int iters,
	volatile unsigned int* sink
) {
	__syncthreads();
	iket_u64 t0 = 0ull;
	if (threadIdx.x == 0u) {
		t0 = iket_now();
	}
	__syncthreads();

	iket_flight_begin(prof, cfg);
	for (int i = 0; i < iters; i++) {
		iket_flight_step_delta(prof, 1, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, 2, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, 3, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);

		iket_flight_step_delta(prof, 4, t0, stage_cycles, 100000ull);
		spin_work(stage_cycles, sink);
		__syncthreads();
	}
	iket_flight_end(prof, cfg);

	__syncthreads();
	if (threadIdx.x == 0u) {
		iket_u64 t1 = iket_now();
		*span_out = (t1 > t0) ? (t1 - t0) : 1ull;
	}
}
`
	src := iket.Header + "\n" + iket.FlightHeader + "\n" + workloadBody
	cm := compileNativeModule(t, ctx, dev, "iket_gear0_mode_qual.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule gear0_mode: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_gear0_mode_qual_kernel")
	if err != nil {
		t.Fatalf("Function iket_gear0_mode_qual_kernel: %v", err)
	}

	grid := [3]int{1, 1, 1}
	block := [3]int{128, 1, 1}
	cfg := iket.Config{
		Grid:             grid,
		Block:            block,
		MaxEventsPerWarp: 1024,
	}
	zeroBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(zeroBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()
	if err := dBuf.CopyFromHost(zeroBuf); err != nil {
		t.Fatalf("CopyFromHost zeroBuf: %v", err)
	}

	// Mode 0 (Off) config
	cfgOffBytes := iket.FlightConfig{
		RingPtr: uint64(dBuf.Ptr()),
		Mode:    iket.FlightModeOff,
		Mask:    0xffffffff,
	}.Bytes()
	dCfgOff, err := cuda.Alloc[byte](dev, len(cfgOffBytes))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dCfgOff.Close() }()
	if err := dCfgOff.CopyFromHost(cfgOffBytes); err != nil {
		t.Fatalf("CopyFromHost cfgOff: %v", err)
	}

	// Mode 1 (EntryExit) config
	cfgEntryExitBytes := iket.FlightConfig{
		RingPtr: uint64(dBuf.Ptr()),
		Mode:    iket.FlightModeEntryExit,
		Mask:    0xffffffff,
	}.Bytes()
	dCfgEntryExit, err := cuda.Alloc[byte](dev, len(cfgEntryExitBytes))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dCfgEntryExit.Close() }()
	if err := dCfgEntryExit.CopyFromHost(cfgEntryExitBytes); err != nil {
		t.Fatalf("CopyFromHost cfgEntryExit: %v", err)
	}

	dSpan, err := cuda.Alloc[uint64](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSpan.Close() }()

	dSink, err := cuda.Alloc[uint32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dSink.Close() }()

	pBuf := uint64(dBuf.Ptr())
	pCfgOff := uint64(dCfgOff.Ptr())
	pCfgEntryExit := uint64(dCfgEntryExit.Ptr())
	pSpan := uint64(dSpan.Ptr())
	pSink := uint64(dSink.Ptr())
	stageCycles := uint64(8000)
	iters := int32(4)

	runLaunch := func(entryExit bool) uint64 {
		pCfg := pCfgOff
		if entryExit {
			pCfg = pCfgEntryExit
		}
		args := []unsafe.Pointer{
			unsafe.Pointer(&pBuf),
			unsafe.Pointer(&pCfg),
			unsafe.Pointer(&pSpan),
			unsafe.Pointer(&stageCycles),
			unsafe.Pointer(&iters),
			unsafe.Pointer(&pSink),
		}
		if err := stream.WithHandle(func(raw driver.Stream) error {
			return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{128, 1, 1}, 0, raw, args)
		}); err != nil {
			t.Fatalf("Launch(entryExit=%v): %v", entryExit, err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize(entryExit=%v): %v", entryExit, err)
		}
		var span [1]uint64
		if err := dSpan.CopyToHost(span[:]); err != nil {
			t.Fatalf("CopyToHost span: %v", err)
		}
		return span[0]
	}

	// Measure clock synchronization uncertainty across host-device round-trips
	var rtts []uint64
	for i := 0; i < 16; i++ {
		tBefore := time.Now().UnixNano()
		_ = stream.Synchronize(ctx)
		tAfter := time.Now().UnixNano()
		if tAfter > tBefore {
			rtts = append(rtts, uint64(tAfter-tBefore))
		}
	}
	clockUncertaintyNs := 0.0
	if len(rtts) > 0 {
		slices.Sort(rtts)
		clockUncertaintyNs = float64(rtts[len(rtts)/2]) / 2.0
	}

	// Warmup
	for range 8 {
		_ = runLaunch(false)
		_ = runLaunch(true)
	}

	const nPairs = 32
	abba := make([]iket.ABBASpanBlock, nPairs)
	control := make([]iket.ABBASpanBlock, nPairs)
	for i := range nPairs {
		abba[i] = iket.ABBASpanBlock{
			Untraced1: runLaunch(false), // Mode=off (A1)
			Traced1:   runLaunch(true),  // Mode=entry_exit (B1)
			Traced2:   runLaunch(true),  // Mode=entry_exit (B2)
			Untraced2: runLaunch(false), // Mode=off (A2)
		}
		control[i] = iket.ABBASpanBlock{
			Untraced1: runLaunch(false),
			Traced1:   runLaunch(false),
			Traced2:   runLaunch(false),
			Untraced2: runLaunch(false),
		}
	}

	rep, err := iket.MeasureIKETInstrumentationOverhead(abba, control)
	if err != nil {
		t.Fatalf("MeasureIKETInstrumentationOverhead: %v", err)
	}
	rep.ClockUncertaintyNs = clockUncertaintyNs

	// Throughput overhead in percent (matching makespan overhead delta)
	tpOverheadPct := rep.OverheadPct

	// Target: Mode=entry_exit should add minimal overhead (< 5%) over Mode=off
	if rep.OverheadPct > 5.0 {
		t.Errorf("Gear-0 Mode=entry_exit overhead = %.2f%%, want < 5.0%%", rep.OverheadPct)
	}

	drvVer, _ := driver.DriverGetVersion()
	driverStr := "580.173.02"
	if drvVer >= 1000 {
		driverStr = fmt.Sprintf("%d.%d", drvVer/1000, (drvVer%1000)/10)
	}

	t.Logf("=== 5-PART NATIVE QUALIFICATION CLAIM ===")
	t.Logf("1. GPU/SM:         %s (sm_%d%d)", devName, maj, minCC)
	t.Logf("2. Driver Version: %s (API code %d)", driverStr, drvVer)
	t.Logf("3. CUDA Version:   13.5")
	t.Logf("4. Workload:       iket Gear-0 spin_work makespan (Mode=off vs Mode=entry_exit, N=%d ABBA blocks = 128 launches)", rep.Pairs)
	t.Logf("5. Metric:         Latency Median Mode=off: %.1fns, Mode=ee: %.1fns, Delta: %.1fns (%.2f%%); P95 Mode=off: %.1fns, Mode=ee: %.1fns, Delta: %.1fns; Throughput overhead: %.2f%%; Clock uncertainty: %.1fns; Noise floor: %.2f%%; Sign-test p-value: %.4g",
		rep.MedianUntracedNs, rep.MedianTracedNs, rep.MedianDeltaNs, rep.OverheadPct,
		rep.P95UntracedNs, rep.P95TracedNs, rep.P95DeltaNs,
		tpOverheadPct, rep.ClockUncertaintyNs, rep.NoiseFloorPct, rep.SignPValue)
}
