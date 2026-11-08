package iket_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestParseEnabledCluster(t *testing.T) {
	cases := []struct {
		name    string
		input   string
		want    [3]int
		wantErr bool
	}{
		{name: "origin", input: "0,0,0", want: [3]int{0, 0, 0}},
		{name: "non_zero_with_spaces", input: " 2, 1 , 3 ", want: [3]int{2, 1, 3}},
		{name: "empty", input: "", wantErr: true},
		{name: "two_coords", input: "0,0", wantErr: true},
		{name: "four_coords", input: "0,0,0,0", wantErr: true},
		{name: "negative", input: "-1,0,0", wantErr: true},
		{name: "non_int", input: "a,0,0", wantErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := iket.ParseEnabledCluster(tc.input)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("ParseEnabledCluster(%q) = %v, want error", tc.input, got)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("ParseEnabledCluster(%q) = (%v, %v), want (%v, nil)", tc.input, got, err, tc.want)
			}
		})
	}
}

func TestResolveEnabledCluster(t *testing.T) {
	const configJSON = `{
  "my_gemm_kernel": [0, 0, 0],
  "my_gemm_kernel_specialized": [2, 1, 0],
  "gemm": [1, 0, 0],
  "epilogue": "all",
  "full_null_kernel": null
}`
	rules, err := iket.ParseEnabledClusterConfig(strings.NewReader(configJSON))
	if err != nil {
		t.Fatalf("ParseEnabledClusterConfig: %v", err)
	}

	globalFallback := &[3]int{3, 2, 1}

	cases := []struct {
		name       string
		global     *[3]int
		kernelName string
		wantCoord  [3]int
		wantFull   bool
	}{
		{
			name:       "exact_match_beats_substring",
			global:     globalFallback,
			kernelName: "my_gemm_kernel",
			wantCoord:  [3]int{0, 0, 0},
			wantFull:   false,
		},
		{
			name:       "longer_substring_beats_shorter",
			global:     globalFallback,
			kernelName: "_ZN7cutlass26my_gemm_kernel_specializedEv",
			wantCoord:  [3]int{2, 1, 0},
			wantFull:   false,
		},
		{
			name:       "substring_match_gemm",
			global:     globalFallback,
			kernelName: "sm90_fp16_gemm_tile_kernel",
			wantCoord:  [3]int{1, 0, 0},
			wantFull:   false,
		},
		{
			name:       "all_string_forces_full_dump",
			global:     globalFallback,
			kernelName: "fused_epilogue_store_kernel",
			wantCoord:  [3]int{0, 0, 0},
			wantFull:   true,
		},
		{
			name:       "null_forces_full_dump",
			global:     globalFallback,
			kernelName: "run_full_null_kernel_v1",
			wantCoord:  [3]int{0, 0, 0},
			wantFull:   true,
		},
		{
			name:       "unmatched_uses_global",
			global:     globalFallback,
			kernelName: "rmsnorm_forward_kernel",
			wantCoord:  [3]int{3, 2, 1},
			wantFull:   false,
		},
		{
			name:       "unmatched_without_global_dumps_all",
			global:     nil,
			kernelName: "rmsnorm_forward_kernel",
			wantCoord:  [3]int{0, 0, 0},
			wantFull:   true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotCoord, gotFull := iket.ResolveEnabledCluster(rules, tc.global, tc.kernelName)
			if gotCoord != tc.wantCoord || gotFull != tc.wantFull {
				t.Fatalf("ResolveEnabledCluster(%q) = (%v, full=%v), want (%v, full=%v)",
					tc.kernelName, gotCoord, gotFull, tc.wantCoord, tc.wantFull)
			}
		})
	}
}

func TestClusterFallbackHostEmu(t *testing.T) {
	// 1. Fail-before control with legacy cudaprofile_block_filter(prof, 99, 0, 0) on a 4-block grid:
	legacySrc := `
#include "cudaprofile.cuh"
__global__ void legacy_block_filter_oob(unsigned char* prof) {
    void* p = cudaprofile_block_filter(prof, 99, 0, 0);
    cudaprofile_mark(p, 1);
}`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	legacyBuf, err := cudaprofile.NewBuffer(cudaprofile.Config{Rings: 1, Capacity: 16})
	if err != nil {
		t.Fatal(err)
	}
	legacyOut, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: legacySrc,
		Flags:  []string{"-I", dir},
		Launch: "eg_emu_launch(dim3(4), dim3(32), 0, legacy_block_filter_oob, prof)",
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: legacyBuf},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	_, legacyErr := cudaprofile.Decode(legacyOut["prof"])
	if !errors.Is(legacyErr, cudaprofile.ErrNoEvents) {
		t.Fatalf("legacy cudaprofile_block_filter(99,0,0) error = %v, want ErrNoEvents", legacyErr)
	}
	t.Logf("fail-before verified: cudaprofile_block_filter(99,0,0) on 4-block grid returned %v (no fallback to 0,0,0)", legacyErr)

	// 2. Pass-after with iket_cluster_filter(prof, 99, 0, 0): out-of-range (99,0,0) falls back to (0,0,0):
	reg, err := iket.NewNames("block_event")
	if err != nil {
		t.Fatal(err)
	}
	src := `#include "iket.cuh"` + "\n" + reg.HeaderDefines("ID_") + `
__global__ void iket_cluster_fallback_kernel(unsigned char* prof) {
    void* p = iket_cluster_filter(prof, 99u, 0u, 0u);
    iket_range_push(p, ID_BLOCK_EVENT, (int)blockIdx.x);
    iket_range_pop(p);
}`
	cfg := iket.Config{
		Grid:             [3]int{4, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
		EnabledCluster:   &[3]int{99, 0, 0},
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_cluster_fallback_kernel",
		Grid:       [3]int{4, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(4), dim3(32), 0, iket_cluster_fallback_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 1 {
		t.Fatalf("len(Ranges) = %d, want 1 (only block 0 after fallback)", len(l.Ranges))
	}
	loc := it.LocationTable[l.Ranges[0].WarpLocIdxs[0]]
	if loc.CTAID != ([3]int{0, 0, 0}) {
		t.Fatalf("recorded CTAID = %v, want [0, 0, 0]", loc.CTAID)
	}
	if gotBlock, err := l.Ranges[0].PayloadVal.Int(); err != nil || gotBlock != 0 {
		t.Fatalf("recorded blockIdx.x payload = (%v, %v), want 0", l.Ranges[0].PayloadVal, err)
	}
}

func TestNativeIKETClusterFallback(t *testing.T) {
	dev, stream := openIKETNativeGate(t)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 1. GPU fail-before contrast with legacy cudaprofile_block_filter(prof, 99, 0, 0) on a 4-block grid:
	legacySrc := cudaprofile.Header + `
extern "C" __global__ void legacy_block_filter_oob_gpu(unsigned char* prof) {
	void* p = cudaprofile_block_filter(prof, 99, 0, 0);
	cudaprofile_mark(p, 1);
}
`
	legacyCM := compileNativeModule(t, ctx, dev, "legacy_block_filter_oob_gpu.cu", legacySrc)
	legacyMod, err := legacyCM.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule legacy: %v", err)
	}
	defer func() { _ = legacyMod.Close() }()
	legacyFn, err := legacyMod.Function("legacy_block_filter_oob_gpu")
	if err != nil {
		t.Fatalf("Function legacy: %v", err)
	}
	legacyHostBuf, err := cudaprofile.NewBuffer(cudaprofile.Config{Rings: 64, Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	dLegacy, err := cudamem.Alloc[byte](dev, len(legacyHostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dLegacy.Free() }()
	if err := dLegacy.CopyFromHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	pLegacy := uint64(dLegacy.Ptr())
	legacyArgs := []unsafe.Pointer{unsafe.Pointer(&pLegacy)}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return legacyFn.Launch([3]uint32{4, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, legacyArgs)
	}); err != nil {
		t.Fatalf("Launch legacy: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize legacy: %v", err)
	}
	if err := dLegacy.CopyToHost(legacyHostBuf); err != nil {
		t.Fatal(err)
	}
	_, legacyErr := cudaprofile.Decode(legacyHostBuf)
	if !errors.Is(legacyErr, cudaprofile.ErrNoEvents) {
		t.Fatalf("legacy cudaprofile_block_filter(99,0,0) on GPU returned %v, want ErrNoEvents", legacyErr)
	}
	t.Logf("GPU fail-before verified: cudaprofile_block_filter(99,0,0) on (4,1,1) GPU grid returned %v (no fallback to 0,0,0)", legacyErr)

	// 2. GPU pass-after with iket_cluster_filter(prof, 99u, 0u, 0u) and EnabledCluster: &[3]int{99, 0, 0}:
	reg, err := iket.NewNames("cluster_step")
	if err != nil {
		t.Fatal(err)
	}

	src := iket.Header + "\n" + reg.HeaderDefines("ID_") + `
extern "C" __global__ void iket_native_cluster_fallback_kernel(unsigned char* prof) {
	void* p = iket_cluster_filter(prof, 99u, 0u, 0u);
	iket_mark(p, ID_CLUSTER_STEP, (int)blockIdx.x);
	iket_range_push(p, ID_CLUSTER_STEP, (int)blockIdx.x);
	iket_range_pop(p);
}
`
	cm := compileNativeModule(t, ctx, dev, "iket_native_cluster_fallback_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("iket_native_cluster_fallback_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := iket.Config{
		Grid:             [3]int{4, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 16,
		EnabledCluster:   &[3]int{99, 0, 0},
	}
	hostBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cudamem.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Free() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.Launch([3]uint32{4, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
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
		KernelName: "iket_native_cluster_fallback_kernel",
		Grid:       [3]int{4, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	}
	it, err := iket.Decode(hostBuf, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	l := it.Launches[0]
	if len(l.Ranges) != 1 || len(l.Markers) != 1 {
		t.Fatalf("ranges=%d markers=%d, want 1 and 1 (only block 0)", len(l.Ranges), len(l.Markers))
	}
	loc := it.LocationTable[l.Ranges[0].WarpLocIdxs[0]]
	if loc.CTAID != ([3]int{0, 0, 0}) {
		t.Fatalf("CTAID = %v, want [0, 0, 0]", loc.CTAID)
	}
	if gotBlock, err := l.Markers[0].PayloadVal.Int(); err != nil || gotBlock != 0 {
		t.Fatalf("marker payload = (%v, %v), want 0", l.Markers[0].PayloadVal, err)
	}

	_, refusedErr := iket.ParseEnabledCluster("bad")
	mutIT := *it
	mutLaunches := append([]iket.Launch(nil), it.Launches...)
	mutMarkers := append([]iket.Marker(nil), l.Markers...)
	mutMarkers[0].LocIdx = 999
	mutLaunches[0].Markers = mutMarkers
	mutIT.Launches = mutLaunches
	planted := 0
	if mutIT.Validate() != nil {
		planted = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "ParseEnabledCluster invalid string", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "out-of-bounds Marker LocIdx", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("GPU pass-after verified: out-of-range cluster (99,0,0) on (4,1,1) GPU grid fell back to CTA %v (ranges=%d, markers=%d)",
		loc.CTAID, len(l.Ranges), len(l.Markers))
}
