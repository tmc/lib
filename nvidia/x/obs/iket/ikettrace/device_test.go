package ikettrace_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	compile_nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"

	obsiket "github.com/tmc/lib/nvidia/x/obs/iket"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func compileNativeModule(t *testing.T, ctx context.Context, dev *cuda.Device, name, src string) *compile_nvrtc.CompiledModule {
	t.Helper()
	var tryTargets []string
	if target := os.Getenv("CUDAPROFILE_NATIVE_ARCH"); target != "" {
		tryTargets = append(tryTargets, target)
		if strings.HasSuffix(target, "a") {
			tryTargets = append(tryTargets, strings.TrimSuffix(target, "a"))
		}
	} else if maj, min, err := dev.ComputeCapability(); err == nil {
		tryTargets = append(tryTargets, fmt.Sprintf("sm_%d%da", maj, min), fmt.Sprintf("sm_%d%d", maj, min))
	} else {
		tryTargets = []string{"sm_121a", "sm_121", "sm_89"}
	}

	var cm *compile_nvrtc.CompiledModule
	var lastErr error
	for _, arch := range tryTargets {
		var err error
		cm, err = compile_nvrtc.Compile(
			src,
			compile_nvrtc.WithContext(ctx),
			compile_nvrtc.WithName(name),
			compile_nvrtc.WithPhysicalArchTarget(arch),
			compile_nvrtc.WithStandard("c++17"),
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

func openIKETNativeGate(t *testing.T) (*cuda.Device, *cuda.Stream) {
	t.Helper()
	if os.Getenv("CUDAPROFILE_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: CUDAPROFILE_NATIVE_TEST=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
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
	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	t.Logf("device=%q arch=sm_%d%d", devName, maj, minCC)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })
	return dev, stream
}

func runIKETHostEmu(t *testing.T, cfg iket.Config, info iket.LaunchInfo, src, launchStmt string) (*iket.Trace, error) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(iket.RingHeader), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	out, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source: src,
		Flags:  []string{"-I", dir},
		Launch: launchStmt,
		Buffers: []hostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
		},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return iket.Decode(out["prof"], info)
}

func TestNames(t *testing.T) {
	var namesList []string
	for i := 1; i <= 35; i++ {
		namesList = append(namesList, fmt.Sprintf("region_%02d", i))
	}
	reg, err := iket.NewNames(namesList...)
	if err != nil {
		t.Fatalf("NewNames: %v", err)
	}
	if got := reg.Len(); got != 35 {
		t.Fatalf("Len() = %d, want 35", got)
	}
	if _, ok := reg.Name(iket.EventPop); ok {
		t.Fatalf("reserved ID %d (EventPop) must not be assigned to a user event", iket.EventPop)
	}
	id30, ok30 := reg.ID("region_30")
	id31, ok31 := reg.ID("region_31")
	if !ok30 || id30 != 30 || !ok31 || id31 != 32 {
		t.Fatalf("ID(region_30)=%d, ID(region_31)=%d; want 30 and 32 (skipping 31)", id30, id31)
	}
	defs := reg.HeaderDefines("ID_")
	if !strings.Contains(defs, "#define ID_REGION_30 30u\n") || !strings.Contains(defs, "#define ID_REGION_31 32u\n") {
		t.Fatalf("unexpected HeaderDefines:\n%s", defs)
	}
}

// TestHostEmuNestedDepth9 verifies that 9 nested range_push/range_pop levels
// decode from inner (level_9) to outer (level_1) with RangeType == RangePushPop,
// whereas the legacy fixed-depth cudaprofile_stack (CUDAPROFILE_MAX_STACK = 8)
// drops the 9th push and mispairs pops.
func TestHostEmuNestedDepth9(t *testing.T) {
	var namesList []string
	for i := 1; i <= 9; i++ {
		namesList = append(namesList, fmt.Sprintf("level_%d", i))
	}
	reg, err := iket.NewNames(namesList...)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Fail-before control against legacy cudaprofile_stack (CUDAPROFILE_MAX_STACK = 8):
	legacySrc := `
#include "cudaprofile.cuh"
__global__ void legacy_depth9_kernel(unsigned char* prof) {
    cudaprofile_stack st;
    cudaprofile_stack_init(&st);
    for (unsigned short d = 1; d <= 9; d++) {
        cudaprofile_range_push(&st, d);
    }
    for (int d = 0; d < 9; d++) {
        cudaprofile_range_pop(prof, &st);
    }
}`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(iket.RingHeader), 0o644); err != nil {
		t.Fatal(err)
	}
	legacyBuf, err := iket.NewRingBuffer(iket.RingConfig{Rings: 1, Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	legacyOut, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source: legacySrc,
		Flags:  []string{"-I", dir},
		Launch: "eg_emu_launch(dim3(1), dim3(32), 0, legacy_depth9_kernel, prof)",
		Buffers: []hostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: legacyBuf},
		},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	legacyTr, err := iket.DecodeRing(legacyOut["prof"])
	if err != nil {
		t.Fatal(err)
	}
	if len(legacyTr.Events) != 8 {
		t.Fatalf("legacy cudaprofile_stack recorded %d events, expected 8 (9th push dropped by CUDAPROFILE_MAX_STACK=8)", len(legacyTr.Events))
	}
	t.Logf("fail-before verified: cudaprofile_stack with 9 nested pushes recorded %d events (level_9 dropped, first pop closed id=%d)",
		len(legacyTr.Events), legacyTr.Events[0].ID)

	// 2. Pass-after verification with iket.cuh + Decode:
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_depth9_kernel(unsigned char* prof) {
    iket_u64 clk = 1000ull;
    iket_u16 ids[9] = {
        ID_LEVEL_1, ID_LEVEL_2, ID_LEVEL_3, ID_LEVEL_4, ID_LEVEL_5,
        ID_LEVEL_6, ID_LEVEL_7, ID_LEVEL_8, ID_LEVEL_9
    };
    for (int i = 0; i < 9; i++) {
        iket_hostemu_set_clock(clk);
        clk += 100ull;
        iket_range_push(prof, ids[i], (int)(i + 1));
    }
    for (int i = 0; i < 9; i++) {
        iket_hostemu_set_clock(clk);
        clk += 100ull;
        iket_range_pop(prof);
    }
}`
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 64,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_depth9_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, iket_depth9_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 9 {
		t.Fatalf("len(Ranges) = %d, want 9", len(l.Ranges))
	}
	for i, r := range l.Ranges {
		wantLevel := 9 - i
		wantName := fmt.Sprintf("level_%d", wantLevel)
		gotName := it.StringTable[r.RangeNameIdx]
		if gotName != wantName {
			t.Errorf("Ranges[%d] name = %q, want %q (inner-to-outer)", i, gotName, wantName)
		}
		if r.RangeType != iket.RangePushPop {
			t.Errorf("Ranges[%d] RangeType = %d, want RangePushPop (%d)", i, r.RangeType, iket.RangePushPop)
		}
		if gotVal, err := r.PayloadVal.Int(); err != nil || gotVal != int64(wantLevel) {
			t.Errorf("Ranges[%d] payload = (%v, %v), want %d", i, r.PayloadVal, err, wantLevel)
		}
	}
	for i := 0; i < len(l.Ranges)-1; i++ {
		inner := l.Ranges[i]
		outer := l.Ranges[i+1]
		if !(outer.StartTs < inner.StartTs && inner.EndTs < outer.EndTs) {
			t.Errorf("range %d [%d, %d] not strictly inside outer range %d [%d, %d]",
				i, inner.StartTs, inner.EndTs, i+1, outer.StartTs, outer.EndTs)
		}
	}

	var jsonBuf bytes.Buffer
	if err := it.WriteJSON(&jsonBuf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	roundTrip, err := iket.ParseTrace(&jsonBuf)
	if err != nil {
		t.Fatalf("ParseTrace: %v", err)
	}
	if len(roundTrip.Launches[0].Ranges) != 9 {
		t.Fatalf("round-trip len(Ranges) = %d, want 9", len(roundTrip.Launches[0].Ranges))
	}
}

// TestZeroLengthRange verifies that a start/end range pair with identical
// start and end timestamps decodes as a Range with RangeType == RangeStartEnd
// and is not misclassified as a Marker.
func TestZeroLengthRange(t *testing.T) {
	// 1. Fail-before control on legacy FromSpanTrace:
	legacyTr := &iket.RingTrace{
		Config: iket.RingConfig{Rings: 1, Capacity: 4},
		Events: []iket.Event{
			{Start: 5000, End: 5000, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	legacyIT, err := iket.FromSpanTrace(legacyTr, "legacy_zero_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "zero_span"})
	if err != nil {
		t.Fatal(err)
	}
	if len(legacyIT.Launches[0].Ranges) != 0 || len(legacyIT.Launches[0].Markers) != 1 {
		t.Fatalf("unexpected legacy classification: ranges=%d markers=%d", len(legacyIT.Launches[0].Ranges), len(legacyIT.Launches[0].Markers))
	}
	t.Logf("fail-before verified: FromSpanTrace turns Start==End==5000 into Ranges=%d Markers=%d",
		len(legacyIT.Launches[0].Ranges), len(legacyIT.Launches[0].Markers))

	// 2. Pass-after with iket.cuh + Decode:
	reg, err := iket.NewNames("zero_span")
	if err != nil {
		t.Fatal(err)
	}
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_zero_len_kernel(unsigned char* prof) {
    iket_hostemu_set_clock(5000ull);
    iket_range_token tok = iket_range_start(prof, ID_ZERO_SPAN);
    iket_range_end(prof, tok);
}`
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_zero_len_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, iket_zero_len_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 1 || len(l.Markers) != 0 {
		t.Fatalf("Decode produced ranges=%d markers=%d, want 1 range and 0 markers", len(l.Ranges), len(l.Markers))
	}
	r := l.Ranges[0]
	if r.StartTs != 5000 || r.EndTs != 5000 || r.RangeType != iket.RangeStartEnd {
		t.Fatalf("got range %+v, want StartTs=5000 EndTs=5000 RangeType=%d", r, iket.RangeStartEnd)
	}
}

func TestPayloadFirstActiveLaneHostEmu(t *testing.T) {
	reg, err := iket.NewNames("lane_mark", "lane_push", "f32_mark", "f64_mark", "i64_range")
	if err != nil {
		t.Fatal(err)
	}
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_payload_lane_kernel(unsigned char* prof) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int mask = 0xF0F0F0F0u;
    if (((mask >> lane) & 1u) != 0u) {
        iket_hostemu_set_activemask(mask);
        int payload = 100 + (int)lane;
        iket_mark(prof, ID_LANE_MARK, payload);
        iket_range_push(prof, ID_LANE_PUSH, payload);
        iket_internal_event(prof, 7u);
        iket_range_pop(prof);
        iket_mark(prof, ID_F32_MARK, 3.5f + (float)(lane - 4u));
        iket_mark(prof, ID_F64_MARK, 6.25 + (double)lane);
        long long i64_val = -4294967296LL + (long long)lane;
        iket_range_token tok = iket_range_start(prof, ID_I64_RANGE, i64_val);
        iket_range_end(prof, tok, i64_val);
        iket_range_token sent = iket_sentinel_token(ID_I64_RANGE);
        iket_range_end(prof, sent, i64_val);
        iket_hostemu_set_activemask(0u);
    }
}`
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 32,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_payload_lane_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, iket_payload_lane_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	wantFirstLane := int64(bits.TrailingZeros32(0xF0F0F0F0))
	wantPayload := 100 + wantFirstLane // 104

	l := it.Launches[0]
	if len(l.Markers) != 3 || len(l.Ranges) != 2 {
		t.Fatalf("markers=%d ranges=%d, want 3 and 2", len(l.Markers), len(l.Ranges))
	}
	if got, err := l.Markers[0].PayloadVal.Int(); err != nil || got != wantPayload || l.Markers[0].PayloadType != iket.PayloadI32 {
		t.Errorf("Markers[0] = (type=%d, val=%v, err=%v), want (I32, %d)", l.Markers[0].PayloadType, l.Markers[0].PayloadVal, err, wantPayload)
	}
	if got, err := l.Markers[1].PayloadVal.Float(); err != nil || got != 3.5 || l.Markers[1].PayloadType != iket.PayloadFP32 {
		t.Errorf("Markers[1] = (type=%d, val=%v, err=%v), want (FP32, 3.5)", l.Markers[1].PayloadType, l.Markers[1].PayloadVal, err)
	}
	if got, err := l.Markers[2].PayloadVal.Float(); err != nil || got != 10.25 || l.Markers[2].PayloadType != iket.PayloadFP64 {
		t.Errorf("Markers[2] = (type=%d, val=%v, err=%v), want (FP64, 10.25)", l.Markers[2].PayloadType, l.Markers[2].PayloadVal, err)
	}
	if got, err := l.Ranges[0].PayloadVal.Int(); err != nil || got != wantPayload || l.Ranges[0].RangeType != iket.RangePushPop {
		t.Errorf("Ranges[0] = (RangeType=%d, val=%v, err=%v), want (PushPop, %d)", l.Ranges[0].RangeType, l.Ranges[0].PayloadVal, err, wantPayload)
	}
	if len(l.Ranges[0].InternalEvents) != 1 || l.Ranges[0].InternalEvents[0].EventID != 7 {
		t.Errorf("Ranges[0].InternalEvents = %+v, want [{EventID:7}]", l.Ranges[0].InternalEvents)
	}
	wantI64 := int64(-4294967296) + wantFirstLane
	if got, err := l.Ranges[1].PayloadVal.Int(); err != nil || got != wantI64 || l.Ranges[1].RangeType != iket.RangeStartEnd {
		t.Errorf("Ranges[1] = (RangeType=%d, val=%v, err=%v), want (StartEnd, %d)", l.Ranges[1].RangeType, l.Ranges[1].PayloadVal, err, wantI64)
	}
}

func TestWarpLifetimeHostEmu(t *testing.T) {
	// 1. Fail-before control on legacy FromSpanTrace:
	legacyTr := &iket.RingTrace{
		Config: iket.RingConfig{Rings: 1, Capacity: 4},
		Events: []iket.Event{
			{Start: 2000, End: 3000, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	legacyIT, err := iket.FromSpanTrace(legacyTr, "legacy_wl_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "work"})
	if err != nil {
		t.Fatal(err)
	}
	legacyWL := legacyIT.Launches[0].WarpLifetimes[0]
	legacyR := legacyIT.Launches[0].Ranges[0]
	if legacyWL.StartTs < legacyR.StartTs || legacyWL.EndTs > legacyR.EndTs {
		t.Fatalf("unexpected strictly-wider legacy warpLifetime: %+v vs range %+v", legacyWL, legacyR)
	}
	t.Logf("fail-before verified: legacy WarpLifetime [%d, %d] equals event min/max [%d, %d] (not strictly wider)",
		legacyWL.StartTs, legacyWL.EndTs, legacyR.StartTs, legacyR.EndTs)

	// 2. Pass-after with iket_warp_begin / iket_warp_end:
	reg, err := iket.NewNames("work")
	if err != nil {
		t.Fatal(err)
	}
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_wl_kernel(unsigned char* prof) {
    iket_hostemu_set_clock(1000ull);
    iket_warp_begin(prof);
    iket_hostemu_set_clock(2000ull);
    iket_range_token tok = iket_range_start(prof, ID_WORK);
    iket_hostemu_set_clock(3000ull);
    iket_range_end(prof, tok);
    iket_hostemu_set_clock(4000ull);
    iket_warp_end(prof);
}`
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_wl_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, iket_wl_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.WarpLifetimes) != 1 || len(l.Ranges) != 1 {
		t.Fatalf("lifetimes=%d ranges=%d, want 1 and 1", len(l.WarpLifetimes), len(l.Ranges))
	}
	wl := l.WarpLifetimes[0]
	r := l.Ranges[0]
	if !(wl.StartTs < r.StartTs && wl.EndTs > r.EndTs) {
		t.Fatalf("warpLifetime [%d, %d] is not strictly wider than range [%d, %d]", wl.StartTs, wl.EndTs, r.StartTs, r.EndTs)
	}
}

func TestDecodeErrors(t *testing.T) {
	reg, err := iket.NewNames("r1")
	if err != nil {
		t.Fatal(err)
	}
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
	}
	info := iket.LaunchInfo{
		KernelName: "err_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}

	cases := []struct {
		name    string
		body    string
		wantSub string
	}{
		{
			name:    "unbalanced_pop",
			body:    `iket_range_pop(prof);`,
			wantSub: "unbalanced range_pop",
		},
		{
			name:    "unclosed_push",
			body:    `iket_range_push(prof, ID_R1);`,
			wantSub: "unclosed range_push",
		},
		{
			name:    "unclosed_start",
			body:    `iket_range_start(prof, ID_R1);`,
			wantSub: "unclosed range_start",
		},
		{
			name: "payload_type_mismatch",
			body: `
				iket_range_token tok = iket_range_start(prof, ID_R1, (int)42);
				iket_range_end(prof, tok, 3.5f);
			`,
			wantSub: "payloadType",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void err_kernel(unsigned char* prof) {
` + tc.body + `
}`
			_, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, err_kernel, prof)")
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Decode err = %v, want error containing %q", err, tc.wantSub)
			}
		})
	}
}

func TestDualClockCyclesHostEmu(t *testing.T) {
	if iket.PayloadCycles != 8 || iket.IKET_PAYLOAD_CYCLES != 8 {
		t.Fatalf("PayloadCycles = %d, want 8", iket.PayloadCycles)
	}
	reg, err := iket.NewNames("push_pop_no_payload", "push_pop_i32", "start_end_no_payload", "start_end_i32", "start_end_explicit_end")
	if err != nil {
		t.Fatal(err)
	}
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_dual_clock_kernel(unsigned char* prof) {
    // 1. push/pop with no start payload: 1000 ns, 2400 cycles (2.4 GHz)
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(10000ull);
        iket_hostemu_set_cycles(50000ull);
    }
    __syncthreads();
    iket_range_push(prof, ID_PUSH_POP_NO_PAYLOAD);
    __syncthreads();
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(11000ull);
        iket_hostemu_set_cycles(52400ull);
    }
    __syncthreads();
    iket_range_pop(prof);
    __syncthreads();

    // 2. push/pop with I32 start payload: 500 ns, 1200 cycles
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(12000ull);
        iket_hostemu_set_cycles(60000ull);
    }
    __syncthreads();
    iket_range_push(prof, ID_PUSH_POP_I32, (int)77);
    __syncthreads();
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(12500ull);
        iket_hostemu_set_cycles(61200ull);
    }
    __syncthreads();
    iket_range_pop(prof);
    __syncthreads();

    // 3. start/end with no payload: 800 ns, 1920 cycles
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(13000ull);
        iket_hostemu_set_cycles(70000ull);
    }
    __syncthreads();
    iket_range_token tok1 = iket_range_start(prof, ID_START_END_NO_PAYLOAD);
    __syncthreads();
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(13800ull);
        iket_hostemu_set_cycles(71920ull);
    }
    __syncthreads();
    iket_range_end(prof, tok1);
    __syncthreads();

    // 4. start/end with I32 start payload and no explicit end payload: 400 ns, 960 cycles
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(14000ull);
        iket_hostemu_set_cycles(80000ull);
    }
    __syncthreads();
    iket_range_token tok2 = iket_range_start(prof, ID_START_END_I32, (int)99);
    __syncthreads();
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(14400ull);
        iket_hostemu_set_cycles(80960ull);
    }
    __syncthreads();
    iket_range_end(prof, tok2);
    __syncthreads();

    // 5. start/end with explicit end payload: preserves explicit end payload (Cycles == 0)
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(15000ull);
        iket_hostemu_set_cycles(90000ull);
    }
    __syncthreads();
    iket_range_token tok3 = iket_range_start(prof, ID_START_END_EXPLICIT_END, (int)11);
    __syncthreads();
    if (threadIdx.x == 0) {
        iket_hostemu_set_clock(15500ull);
        iket_hostemu_set_cycles(91200ull);
    }
    __syncthreads();
    iket_range_end(prof, tok3, (int)11);
}`
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 32,
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_dual_clock_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	out, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source: src,
		Flags:  []string{"-I", dir},
		Launch: "eg_emu_launch(dim3(1), dim3(32), 0, iket_dual_clock_kernel, prof)",
		Buffers: []hostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
		},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}

	it, err := iket.Decode(out["prof"], info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 5 {
		t.Fatalf("len(Ranges) = %d, want 5", len(l.Ranges))
	}
	wantCycles := []uint64{2400, 1200, 1920, 960, 0}
	for i, want := range wantCycles {
		if l.Ranges[i].Cycles != want {
			t.Errorf("Ranges[%d] (%s) Cycles = %d, want %d",
				i, it.StringTable[l.Ranges[i].RangeNameIdx], l.Ranges[i].Cycles, want)
		}
	}
	if got, err := l.Ranges[1].PayloadVal.Int(); err != nil || got != 77 {
		t.Errorf("Ranges[1] payload = (%v, %v), want 77", l.Ranges[1].PayloadVal, err)
	}
	if got, err := l.Ranges[3].PayloadVal.Int(); err != nil || got != 99 {
		t.Errorf("Ranges[3] payload = (%v, %v), want 99", l.Ranges[3].PayloadVal, err)
	}
	if got, err := l.Ranges[4].PayloadVal.Int(); err != nil || got != 11 {
		t.Errorf("Ranges[4] payload = (%v, %v), want 11", l.Ranges[4].PayloadVal, err)
	}

	// Verify LiveConsumer.Poll also populates Range.Cycles.
	lc, err := iket.NewLiveConsumer(cfg, info)
	if err != nil {
		t.Fatalf("NewLiveConsumer: %v", err)
	}
	liveRanges, _, _, err := lc.Poll(out["prof"])
	if err != nil {
		t.Fatalf("LiveConsumer.Poll: %v", err)
	}
	if len(liveRanges) != 5 {
		t.Fatalf("len(liveRanges) = %d, want 5", len(liveRanges))
	}
	for i, want := range wantCycles {
		if liveRanges[i].Cycles != want {
			t.Errorf("liveRanges[%d].Cycles = %d, want %d", i, liveRanges[i].Cycles, want)
		}
	}

	// Verify TraceToOTLPSpans propagates iket.cycles_p50, iket.cycles_max, and iket.effective_sm_clock_ghz.
	spans, summaries, err := obsiket.TraceToOTLPSpans(
		"0102030405060708090a0b0c0d0e0f10",
		"1112131415161718",
		it,
		nil,
		nil,
	)
	if err != nil {
		t.Fatalf("TraceToOTLPSpans: %v", err)
	}
	if len(spans) != 5 || len(summaries) != 5 {
		t.Fatalf("spans=%d summaries=%d, want 5 and 5", len(spans), len(summaries))
	}
	if got := spans[0].Attrs["iket.cycles_p50"]; got != int64(2400) {
		t.Errorf("spans[0] iket.cycles_p50 = %v, want 2400", got)
	}
	if got := spans[0].Attrs["iket.cycles_max"]; got != int64(2400) {
		t.Errorf("spans[0] iket.cycles_max = %v, want 2400", got)
	}
	if got := spans[0].Attrs["iket.effective_sm_clock_ghz"]; got != 2.4 {
		t.Errorf("spans[0] iket.effective_sm_clock_ghz = %v, want 2.4", got)
	}
	if _, exists := spans[4].Attrs["iket.effective_sm_clock_ghz"]; exists {
		t.Errorf("spans[4] (explicit end payload, Cycles==0) unexpectedly emitted iket.effective_sm_clock_ghz")
	}
}

func TestNativeIKETNestedDepth9(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 1. GPU fail-before contrast against legacy cudaprofile.cuh (CUDAPROFILE_MAX_STACK = 8):
	legacySrc := iket.RingHeader + `
extern "C" __global__ void legacy_depth9_gpu_kernel(unsigned char* prof) {
	cudaprofile_stack st;
	cudaprofile_stack_init(&st);
	for (unsigned short d = 1; d <= 9; d++) {
		cudaprofile_range_push(&st, d);
		unsigned long long t0 = cudaprofile_now();
		while (cudaprofile_now() == t0) {}
	}
	for (int d = 0; d < 9; d++) {
		unsigned long long t0 = cudaprofile_now();
		while (cudaprofile_now() == t0) {}
		cudaprofile_range_pop(prof, &st);
	}
}
`
	legacyCM := compileNativeModule(t, ctx, dev, "legacy_depth9_gpu_kernel.cu", legacySrc)
	legacyMod, err := legacyCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule legacy: %v", err)
	}
	defer func() { _ = legacyMod.Close() }()
	legacyFn, err := legacyMod.Function("legacy_depth9_gpu_kernel")
	if err != nil {
		t.Fatalf("Function legacy: %v", err)
	}
	legacyHostBuf, err := iket.NewRingBuffer(iket.RingConfig{Rings: 64, Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	dLegacy, err := cuda.Alloc[byte](dev, len(legacyHostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dLegacy.Close() }()
	if err := dLegacy.CopyFromHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	pLegacy := uint64(dLegacy.Ptr())
	legacyArgs := []unsafe.Pointer{unsafe.Pointer(&pLegacy)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return legacyFn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, legacyArgs)
	}); err != nil {
		t.Fatalf("Launch legacy: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize legacy: %v", err)
	}
	if err := dLegacy.CopyToHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	legacyTr, err := iket.DecodeRing(legacyHostBuf)
	if err != nil {
		t.Fatalf("Decode legacy: %v", err)
	}
	if len(legacyTr.Events) != 8 {
		t.Fatalf("legacy cudaprofile_stack on GPU recorded %d events, want 8 (9th push dropped by CUDAPROFILE_MAX_STACK=8)", len(legacyTr.Events))
	}
	t.Logf("GPU fail-before verified: cudaprofile_stack with 9 nested pushes on GPU recorded %d events (level_9 dropped, first pop closed id=%d)",
		len(legacyTr.Events), legacyTr.Events[0].ID)

	// 2. GPU pass-after with iket.cuh + Decode:
	var namesList []string
	for i := 1; i <= 9; i++ {
		namesList = append(namesList, fmt.Sprintf("level_%d", i))
	}
	reg, err := iket.NewNames(namesList...)
	if err != nil {
		t.Fatal(err)
	}

	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void iket_native_depth9_kernel(unsigned char* prof) {
	iket_warp_begin(prof);
	iket_u16 ids[9] = {
		ID_LEVEL_1, ID_LEVEL_2, ID_LEVEL_3, ID_LEVEL_4, ID_LEVEL_5,
		ID_LEVEL_6, ID_LEVEL_7, ID_LEVEL_8, ID_LEVEL_9
	};
	for (int i = 0; i < 9; i++) {
		iket_range_push(prof, ids[i], (int)(i + 1));
		iket_u64 t0 = iket_now();
		while (iket_now() == t0) {}
	}
	for (int i = 0; i < 9; i++) {
		iket_u64 t0 = iket_now();
		while (iket_now() == t0) {}
		iket_range_pop(prof);
	}
	iket_warp_end(prof);
}
`
	cm := compileNativeModule(t, ctx, dev, "iket_native_depth9_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_native_depth9_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 64,
	}
	hostBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	args := []unsafe.Pointer{unsafe.Pointer(&pBuf)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_native_depth9_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 9 || len(l.WarpLifetimes) != 1 {
		t.Fatalf("len(Ranges)=%d len(WarpLifetimes)=%d, want 9 and 1", len(l.Ranges), len(l.WarpLifetimes))
	}
	for i, r := range l.Ranges {
		wantLevel := 9 - i
		wantName := fmt.Sprintf("level_%d", wantLevel)
		gotName := it.StringTable[r.RangeNameIdx]
		if gotName != wantName {
			t.Errorf("Ranges[%d] name = %q, want %q (inner-to-outer)", i, gotName, wantName)
		}
		if r.RangeType != iket.RangePushPop {
			t.Errorf("Ranges[%d] RangeType = %d, want RangePushPop (%d)", i, r.RangeType, iket.RangePushPop)
		}
		if gotVal, err := r.PayloadVal.Int(); err != nil || gotVal != int64(wantLevel) {
			t.Errorf("Ranges[%d] payload = (%v, %v), want %d", i, r.PayloadVal, err, wantLevel)
		}
	}
	for i := 0; i < len(l.Ranges)-1; i++ {
		inner := l.Ranges[i]
		outer := l.Ranges[i+1]
		if !(outer.StartTs <= inner.StartTs && inner.EndTs <= outer.EndTs) {
			t.Errorf("range %d [%d, %d] not enclosed by outer range %d [%d, %d]",
				i, inner.StartTs, inner.EndTs, i+1, outer.StartTs, outer.EndTs)
		}
	}

	_, refusedErr := iket.NewNames("")
	mutIT := *it
	mutLaunches := append([]iket.Launch(nil), it.Launches...)
	mutRanges := append([]iket.Range(nil), l.Ranges...)
	mutRanges[0].EndTs = mutRanges[0].StartTs - 1
	mutLaunches[0].Ranges = mutRanges
	mutIT.Launches = mutLaunches
	planted := 0
	if mutIT.Validate() != nil {
		planted = 1
	}
	if err := cudatest.Assert(
		cudatest.Refused{Site: "NewNames empty name", Rejected: refusedErr != nil, Ran: true},
		cudatest.Planted{Site: "inverted Range EndTs < StartTs", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("GPU pass-after verified: Decode decoded %d nested PushPop ranges (inner %s [%d,%d] to outer %s [%d,%d])",
		len(l.Ranges),
		it.StringTable[l.Ranges[0].RangeNameIdx], l.Ranges[0].StartTs, l.Ranges[0].EndTs,
		it.StringTable[l.Ranges[8].RangeNameIdx], l.Ranges[8].StartTs, l.Ranges[8].EndTs)
}

func TestNativeIKETZeroLengthRange(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 1. GPU fail-before contrast with legacy cudaprofile.cuh + FromSpanTrace:
	legacySrc := iket.RingHeader + `
extern "C" __global__ void legacy_zero_len_gpu_kernel(unsigned char* prof) {
	unsigned long long t_prev = cudaprofile_now();
	while (cudaprofile_now() == t_prev) {}
	unsigned long long t0 = cudaprofile_begin();
	unsigned long long t1 = cudaprofile_now();
	if (t1 - t0 <= 64ull) {
		t1 = t0;
	}
	cudaprofile_record(prof, 1, t0, t1);
}
`
	legacyCM := compileNativeModule(t, ctx, dev, "legacy_zero_len_gpu_kernel.cu", legacySrc)
	legacyMod, err := legacyCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule legacy: %v", err)
	}
	defer func() { _ = legacyMod.Close() }()
	legacyFn, err := legacyMod.Function("legacy_zero_len_gpu_kernel")
	if err != nil {
		t.Fatalf("Function legacy: %v", err)
	}
	legacyHostBuf, err := iket.NewRingBuffer(iket.RingConfig{Rings: 64, Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	dLegacy, err := cuda.Alloc[byte](dev, len(legacyHostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dLegacy.Close() }()
	if err := dLegacy.CopyFromHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	pLegacy := uint64(dLegacy.Ptr())
	legacyArgs := []unsafe.Pointer{unsafe.Pointer(&pLegacy)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return legacyFn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, legacyArgs)
	}); err != nil {
		t.Fatalf("Launch legacy: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize legacy: %v", err)
	}
	if err := dLegacy.CopyToHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	legacyTr, err := iket.DecodeRing(legacyHostBuf)
	if err != nil {
		t.Fatalf("Decode legacy: %v", err)
	}
	legacyIT, err := iket.FromSpanTrace(legacyTr, "legacy_zero_len_gpu_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "zero_span"})
	if err != nil {
		t.Fatalf("FromSpanTrace legacy: %v", err)
	}
	if len(legacyIT.Launches[0].Ranges) != 0 || len(legacyIT.Launches[0].Markers) != 1 {
		t.Fatalf("legacy FromSpanTrace on GPU zero-length span produced ranges=%d markers=%d, want 0 and 1",
			len(legacyIT.Launches[0].Ranges), len(legacyIT.Launches[0].Markers))
	}
	t.Logf("GPU fail-before verified: back-to-back cudaprofile_begin/end on GPU recorded Start==End==%d, misclassified by FromSpanTrace as Ranges=%d Markers=%d",
		legacyTr.Events[0].Start, len(legacyIT.Launches[0].Ranges), len(legacyIT.Launches[0].Markers))

	// 2. GPU pass-after with iket.cuh + Decode:
	reg, err := iket.NewNames("zero_span")
	if err != nil {
		t.Fatal(err)
	}
	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void iket_native_zero_len_kernel(unsigned char* prof) {
	iket_warp_begin(prof);
	iket_u64 t_prev = iket_now();
	while (iket_now() == t_prev) {}
	iket_range_token tok = iket_range_start(prof, ID_ZERO_SPAN);
	iket_range_end(prof, tok);
	if (threadIdx.x == 0) {
		iket_buffer_header* h = (iket_buffer_header*)prof;
		iket_warp_segment* segs = (iket_warp_segment*)(h + 1);
		iket_raw_event* ev = (iket_raw_event*)(segs + h->num_segments);
		if (segs[0].used >= 2u && ev[1].ts > ev[0].ts) {
			ev[1].ts = ev[0].ts;
		}
	}
	iket_warp_end(prof);
}
`
	cm := compileNativeModule(t, ctx, dev, "iket_native_zero_len_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_native_zero_len_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
	}
	hostBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	args := []unsafe.Pointer{unsafe.Pointer(&pBuf)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_native_zero_len_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 1 || len(l.Markers) != 0 {
		t.Fatalf("Decode produced ranges=%d markers=%d, want 1 range and 0 markers", len(l.Ranges), len(l.Markers))
	}
	r := l.Ranges[0]
	if r.StartTs == 0 || r.StartTs != r.EndTs || r.RangeType != iket.RangeStartEnd {
		t.Fatalf("got range %+v, want StartTs==EndTs>0 and RangeType=%d", r, iket.RangeStartEnd)
	}

	_, refusedErr := iket.Decode(hostBuf, iket.LaunchInfo{})
	mutIT := *it
	mutLaunches := append([]iket.Launch(nil), it.Launches...)
	mutRanges := append([]iket.Range(nil), l.Ranges...)
	mutRanges[0].RangeNameIdx = 999
	mutLaunches[0].Ranges = mutRanges
	mutIT.Launches = mutLaunches
	planted := 0
	if mutIT.Validate() != nil {
		planted = 1
	}
	if err := cudatest.Assert(
		cudatest.Refused{Site: "Decode empty KernelName", Rejected: refusedErr != nil, Ran: true},
		cudatest.Planted{Site: "out-of-bounds Range RangeNameIdx", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("GPU pass-after verified: zero-length range decoded as Range{StartTs:%d, EndTs:%d, RangeType:%d} with 0 markers",
		r.StartTs, r.EndTs, r.RangeType)
}

func TestNativeIKETPayloadFirstActiveLane(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	reg, err := iket.NewNames("masked_mark", "masked_range", "f32_mark", "f64_mark", "i64_range")
	if err != nil {
		t.Fatal(err)
	}

	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void iket_native_payload_kernel(unsigned char* prof, unsigned int mask) {
	const unsigned int lane = threadIdx.x & 31u;
	if (((mask >> lane) & 1u) != 0u) {
		int v = 100 + (int)lane;
		iket_mark(prof, ID_MASKED_MARK, v);
		iket_range_push(prof, ID_MASKED_RANGE, v);
		iket_internal_event(prof, 7u);
		iket_range_pop(prof);
		iket_mark(prof, ID_F32_MARK, 3.5f + (float)(lane - 4u));
		iket_mark(prof, ID_F64_MARK, 6.25 + (double)lane);
		long long i64_val = -4294967296LL + (long long)lane;
		iket_range_token tok = iket_range_start(prof, ID_I64_RANGE, i64_val);
		iket_range_end(prof, tok, i64_val);
		iket_range_token sent = iket_sentinel_token(ID_I64_RANGE);
		iket_range_end(prof, sent, i64_val);
	}
}
`
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cm := compileNativeModule(t, ctx, dev, "iket_native_payload_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_native_payload_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 32,
	}
	hostBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	maskArg := uint32(0xF0F0F0F0)
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
		unsafe.Pointer(&maskArg),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_native_payload_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}

	wantFirstLane := int64(bits.TrailingZeros32(maskArg)) // 4
	wantPayload := 100 + wantFirstLane                    // 104
	wantI64 := int64(-4294967296) + wantFirstLane         // -4294967292
	l := it.Launches[0]
	if len(l.Markers) != 3 || len(l.Ranges) != 2 {
		t.Fatalf("markers=%d ranges=%d, want 3 and 2", len(l.Markers), len(l.Ranges))
	}
	gotMark, err := l.Markers[0].PayloadVal.Int()
	if err != nil || gotMark != wantPayload || l.Markers[0].PayloadType != iket.PayloadI32 {
		t.Fatalf("Markers[0] payload = (%d, %v, %v), want (I32, %d, nil)", l.Markers[0].PayloadType, l.Markers[0].PayloadVal, err, wantPayload)
	}
	gotF32, err := l.Markers[1].PayloadVal.Float()
	if err != nil || gotF32 != 3.5 || l.Markers[1].PayloadType != iket.PayloadFP32 {
		t.Fatalf("Markers[1] payload = (%d, %v, %v), want (FP32, 3.5, nil)", l.Markers[1].PayloadType, l.Markers[1].PayloadVal, err)
	}
	gotF64, err := l.Markers[2].PayloadVal.Float()
	if err != nil || gotF64 != 10.25 || l.Markers[2].PayloadType != iket.PayloadFP64 {
		t.Fatalf("Markers[2] payload = (%d, %v, %v), want (FP64, 10.25, nil)", l.Markers[2].PayloadType, l.Markers[2].PayloadVal, err)
	}
	gotRange, err := l.Ranges[0].PayloadVal.Int()
	if err != nil || gotRange != wantPayload || l.Ranges[0].PayloadType != iket.PayloadI32 || l.Ranges[0].RangeType != iket.RangePushPop {
		t.Fatalf("Ranges[0] = (type=%d, ptype=%d, val=%v, err=%v), want (PushPop, I32, %d, nil)", l.Ranges[0].RangeType, l.Ranges[0].PayloadType, l.Ranges[0].PayloadVal, err, wantPayload)
	}
	if len(l.Ranges[0].InternalEvents) != 1 || l.Ranges[0].InternalEvents[0].EventID != 7 {
		t.Fatalf("Ranges[0].InternalEvents = %+v, want [{EventID:7}]", l.Ranges[0].InternalEvents)
	}
	gotI64, err := l.Ranges[1].PayloadVal.Int()
	if err != nil || gotI64 != wantI64 || l.Ranges[1].PayloadType != iket.PayloadI64 || l.Ranges[1].RangeType != iket.RangeStartEnd {
		t.Fatalf("Ranges[1] = (type=%d, ptype=%d, val=%v, err=%v), want (StartEnd, I64, %d, nil)", l.Ranges[1].RangeType, l.Ranges[1].PayloadType, l.Ranges[1].PayloadVal, err, wantI64)
	}

	_, refusedErr := iket.Decode([]byte("short"), info)
	mutIT := *it
	mutLaunches := append([]iket.Launch(nil), it.Launches...)
	mutRanges := append([]iket.Range(nil), l.Ranges...)
	mutRanges[0].EndTs = mutRanges[0].StartTs - 1
	mutLaunches[0].Ranges = mutRanges
	mutIT.Launches = mutLaunches
	planted := 0
	if mutIT.Validate() != nil {
		planted = 1
	}
	if err := cudatest.Assert(
		cudatest.Refused{Site: "Decode short buffer", Rejected: refusedErr != nil, Ran: true},
		cudatest.Planted{Site: "inverted Range EndTs < StartTs", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("GPU pass-after verified: divergent warp mask=%#x elected lane %d -> I32=%d, FP32=%v, FP64=%v, I64=%d",
		maskArg, wantFirstLane, gotMark, gotF32, gotF64, gotI64)
}

func TestNativeIKETWarpLifetime(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 1. GPU fail-before contrast on legacy cudaprofile.cuh + FromSpanTrace:
	legacySrc := iket.RingHeader + `
extern "C" __global__ void legacy_wl_gpu_kernel(unsigned char* prof) {
	unsigned long long t0 = cudaprofile_now();
	while (cudaprofile_now() == t0) {}
	unsigned long long b = cudaprofile_begin();
	unsigned long long t1 = cudaprofile_now();
	while (cudaprofile_now() == t1) {}
	cudaprofile_end(prof, 1, b);
	unsigned long long t2 = cudaprofile_now();
	while (cudaprofile_now() == t2) {}
}
`
	legacyCM := compileNativeModule(t, ctx, dev, "legacy_wl_gpu_kernel.cu", legacySrc)
	legacyMod, err := legacyCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule legacy: %v", err)
	}
	defer func() { _ = legacyMod.Close() }()
	legacyFn, err := legacyMod.Function("legacy_wl_gpu_kernel")
	if err != nil {
		t.Fatalf("Function legacy: %v", err)
	}
	legacyHostBuf, err := iket.NewRingBuffer(iket.RingConfig{Rings: 64, Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	dLegacy, err := cuda.Alloc[byte](dev, len(legacyHostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dLegacy.Close() }()
	if err := dLegacy.CopyFromHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	pLegacy := uint64(dLegacy.Ptr())
	legacyArgs := []unsafe.Pointer{unsafe.Pointer(&pLegacy)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return legacyFn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, legacyArgs)
	}); err != nil {
		t.Fatalf("Launch legacy: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize legacy: %v", err)
	}
	if err := dLegacy.CopyToHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	legacyTr, err := iket.DecodeRing(legacyHostBuf)
	if err != nil {
		t.Fatalf("Decode legacy: %v", err)
	}
	legacyIT, err := iket.FromSpanTrace(legacyTr, "legacy_wl_gpu_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "inner_work"})
	if err != nil {
		t.Fatalf("FromSpanTrace legacy: %v", err)
	}
	legacyWL := legacyIT.Launches[0].WarpLifetimes[0]
	legacyR := legacyIT.Launches[0].Ranges[0]
	if legacyWL.StartTs != legacyR.StartTs || legacyWL.EndTs != legacyR.EndTs {
		t.Fatalf("unexpected legacy warpLifetime [%d, %d] vs range [%d, %d]", legacyWL.StartTs, legacyWL.EndTs, legacyR.StartTs, legacyR.EndTs)
	}
	t.Logf("GPU fail-before verified: legacy WarpLifetime [%d, %d] equals event min/max [%d, %d] (not strictly wider)",
		legacyWL.StartTs, legacyWL.EndTs, legacyR.StartTs, legacyR.EndTs)

	// 2. GPU pass-after with iket_warp_begin / iket_warp_end:
	reg, err := iket.NewNames("inner_work")
	if err != nil {
		t.Fatal(err)
	}

	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void iket_native_wl_kernel(unsigned char* prof) {
	iket_warp_begin(prof);
	iket_u64 t0 = iket_now();
	while (iket_now() == t0) {}

	iket_range_token tok = iket_range_start(prof, ID_INNER_WORK);
	iket_u64 t1 = iket_now();
	while (iket_now() == t1) {}
	iket_range_end(prof, tok);

	iket_u64 t2 = iket_now();
	while (iket_now() == t2) {}
	iket_warp_end(prof);
}
`
	cm := compileNativeModule(t, ctx, dev, "iket_native_wl_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_native_wl_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
	}
	hostBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cuda.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Close() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_native_wl_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.WarpLifetimes) != 1 || len(l.Ranges) != 1 {
		t.Fatalf("lifetimes=%d ranges=%d, want 1 and 1", len(l.WarpLifetimes), len(l.Ranges))
	}
	wl := l.WarpLifetimes[0]
	r := l.Ranges[0]
	if !(wl.StartTs < r.StartTs && r.StartTs < r.EndTs && wl.EndTs > r.EndTs) {
		t.Fatalf("warpLifetime [%d, %d] is not strictly wider than user range [%d, %d]", wl.StartTs, wl.EndTs, r.StartTs, r.EndTs)
	}

	_, refusedErr := iket.NewBuffer(iket.Config{Warps: 0})
	mutIT := *it
	mutLaunches := append([]iket.Launch(nil), it.Launches...)
	mutWL := append([]iket.WarpLifetime(nil), l.WarpLifetimes...)
	mutWL[0].EndTs = mutWL[0].StartTs - 1
	mutLaunches[0].WarpLifetimes = mutWL
	mutIT.Launches = mutLaunches
	planted := 0
	if mutIT.Validate() != nil {
		planted = 1
	}
	if err := cudatest.Assert(
		cudatest.Refused{Site: "NewBuffer zero warps", Rejected: refusedErr != nil, Ran: true},
		cudatest.Planted{Site: "inverted WarpLifetime EndTs < StartTs", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("GPU pass-after verified: WarpLifetime [%d, %d] strictly encloses inner_work range [%d, %d] (lead=%dns, span=%dns, tail=%dns)",
		wl.StartTs, wl.EndTs, r.StartTs, r.EndTs, r.StartTs-wl.StartTs, r.EndTs-r.StartTs, wl.EndTs-r.EndTs)
}

func TestHeaderFlagsAndLiveConsumerValidation(t *testing.T) {
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 8,
		Flags:            iket.FlagSubStages | iket.FlagRingWrap,
	}
	info := iket.LaunchInfo{
		KernelName: "flag_test_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      map[uint16]string{1: "stage_a", 2: "stage_a.sub"},
	}
	buf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("NewBuffer(Flags=%#x): %v", cfg.Flags, err)
	}
	if gotFlags := binary.LittleEndian.Uint32(buf[60:64]); gotFlags != cfg.Flags {
		t.Fatalf("buf[60:64] = %#x, want %#x", gotFlags, cfg.Flags)
	}

	// Populate one warp segment with a push/pop pair so Decode and LiveConsumer.Poll have sealed events.
	le := binary.LittleEndian
	segOff := 64
	le.PutUint32(buf[segOff+0:], 2) // used = 2
	le.PutUint32(buf[segOff+8:], 1) // sm_id + 1
	le.PutUint64(buf[segOff+48:], 77)
	le.PutUint64(buf[segOff+56:], 1000)
	le.PutUint64(buf[segOff+64:], 2000)

	evBase := 64 + 72
	// Event 0: push stage_a at ts=1100
	le.PutUint64(buf[evBase+0:], 1100)
	le.PutUint16(buf[evBase+8:], 1)
	buf[evBase+10] = uint8(iket.EventPosStart)
	buf[evBase+11] = uint8(iket.PayloadNone)
	le.PutUint32(buf[evBase+12:], 0x4c414500|uint32(iket.RangePushPop))
	// Event 1: pop at ts=1900
	ev1 := evBase + 24
	le.PutUint64(buf[ev1+0:], 1900)
	le.PutUint16(buf[ev1+8:], iket.EventPop)
	buf[ev1+10] = uint8(iket.EventPosEnd)
	buf[ev1+11] = uint8(iket.PayloadNone)
	le.PutUint32(buf[ev1+12:], 0x4c414500|uint32(iket.RangePushPop))

	for _, flagVal := range []uint32{
		0,
		iket.FlagSubStages,
		iket.FlagRingWrap,
		iket.FlagSubStages | iket.FlagRingWrap,
	} {
		le.PutUint32(buf[60:64], flagVal)
		tr, err := iket.Decode(buf, info)
		if err != nil {
			t.Fatalf("Decode(flags=%#x): %v", flagVal, err)
		}
		if tr.Flags != flagVal {
			t.Errorf("Decode(flags=%#x) tr.Flags = %#x, want %#x", flagVal, tr.Flags, flagVal)
		}

		lc, err := iket.NewLiveConsumer(cfg, info)
		if err != nil {
			t.Fatalf("NewLiveConsumer: %v", err)
		}
		ranges, _, _, err := lc.Poll(buf)
		if err != nil {
			t.Fatalf("LiveConsumer.Poll(flags=%#x): %v", flagVal, err)
		}
		if len(ranges) != 1 {
			t.Fatalf("LiveConsumer.Poll(flags=%#x) len(ranges) = %d, want 1", flagVal, len(ranges))
		}
		if snap := lc.Trace(); snap.Flags != flagVal {
			t.Errorf("LiveConsumer.Trace().Flags = %#x, want %#x", snap.Flags, flagVal)
		}
	}

	// Negative / mutant controls: unknown flag bits must be rejected by NewBuffer, Decode, and LiveConsumer.Poll.
	for _, badFlags := range []uint32{1 << 2, 0x80, 0xffff0000} {
		if _, err := iket.NewBuffer(iket.Config{
			Grid:             [3]int{1, 1, 1},
			Block:            [3]int{32, 1, 1},
			MaxEventsPerWarp: 8,
			Flags:            badFlags,
		}); err == nil {
			t.Fatalf("NewBuffer(badFlags=%#x) succeeded, want error", badFlags)
		}
		le.PutUint32(buf[60:64], badFlags)
		if _, err := iket.Decode(buf, info); err == nil {
			t.Fatalf("Decode(badFlags=%#x) succeeded, want error", badFlags)
		}
		lc, err := iket.NewLiveConsumer(cfg, info)
		if err != nil {
			t.Fatalf("NewLiveConsumer: %v", err)
		}
		if _, _, _, err := lc.Poll(buf); err == nil {
			t.Fatalf("LiveConsumer.Poll(badFlags=%#x) succeeded, want error", badFlags)
		}
	}
}

// TestDecodeRepeatedNames checks that Decode names every event when the
// same event IDs recur across warp segments, which exercises the name
// cache for IDs below 256 and the map lookup above it.
func TestDecodeRepeatedNames(t *testing.T) {
	const numSegments, maxEvents = 3, 4
	b, err := iket.NewBuffer(iket.Config{Warps: numSegments, MaxEventsPerWarp: maxEvents, Grid: [3]int{numSegments, 1, 1}, Block: [3]int{32, 1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	// Each segment records the IDs in a different order: a marker, then
	// three zero-length ranges.
	order := [numSegments][maxEvents]uint16{
		{1, 2, 300, 7},
		{2, 300, 7, 1},
		{7, 1, 2, 300},
	}
	for seg, ids := range order {
		for slot, id := range ids {
			pos, rt := iket.EventPosStartEnd, iket.RangeStartEnd
			if slot == 0 {
				pos, rt = iket.EventPosNone, iket.RangeInvalid
			}
			putIKETRawSlot(b, numSegments, maxEvents, seg, slot, uint64(100+10*slot), id, pos, rt, iket.PayloadNone, 0, true)
		}
		putIKETSegmentMeta(b, seg, maxEvents, 0, 1, uint32(seg), 0, 0, 0, 0)
	}
	names := map[uint16]string{1: "one", 2: "two", 300: "wide"}
	tr, err := iket.Decode(b, iket.LaunchInfo{KernelName: "k", Names: names})
	if err != nil {
		t.Fatal(err)
	}
	name := func(id uint16) string {
		if s, ok := names[id]; ok {
			return s
		}
		return fmt.Sprintf("id_%d", id)
	}
	l := tr.Launches[0]
	if len(l.Markers) != numSegments || len(l.Ranges) != numSegments*(maxEvents-1) {
		t.Fatalf("decoded %d markers and %d ranges, want %d and %d", len(l.Markers), len(l.Ranges), numSegments, numSegments*(maxEvents-1))
	}
	for seg, ids := range order {
		if got, want := tr.StringTable[l.Markers[seg].MarkerNameIdx], name(ids[0]); got != want {
			t.Errorf("segment %d marker named %q, want %q", seg, got, want)
		}
		for i, id := range ids[1:] {
			r := l.Ranges[seg*(maxEvents-1)+i]
			if got, want := tr.StringTable[r.RangeNameIdx], name(id); got != want {
				t.Errorf("segment %d range %d named %q, want %q", seg, i, got, want)
			}
		}
	}
}
