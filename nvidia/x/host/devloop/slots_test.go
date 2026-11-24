package devloop

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const sampleGatherTopKSource = `#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void gather_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_dim,
    int top_k) {
    int token = blockIdx.x;
    if (token >= num_tokens) return;
    int k_idx = blockIdx.y;
    if (k_idx >= top_k) return;
    int src_row = topk_ids[token * top_k + k_idx];
    float weight = topk_weights[token * top_k + k_idx];
    const __nv_bfloat16* src = hidden + ((int64_t)src_row * hidden_dim);
    __nv_bfloat16* dst = out + (((int64_t)token * top_k + k_idx) * hidden_dim);
    for (int col = threadIdx.x; col < hidden_dim; col += blockDim.x) {
        float val = __bfloat162float(src[col]) * weight;
        dst[col] = __float2bfloat16(val);
    }
}
`

const sampleMoERouterSource = `#include <stdint.h>
#include <math.h>

extern "C" __global__ void moe_router_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale) {
    int token = blockIdx.x;
    if (token >= num_tokens || threadIdx.x != 0) return;
    const float* row = logits + ((int64_t)token * num_experts);
    int32_t* out_ids = topk_ids + ((int64_t)token * top_k);
    float* out_w = topk_weights + ((int64_t)token * top_k);
    for (int k = 0; k < top_k; ++k) {
        out_ids[k] = k % num_experts;
        out_w[k] = (row[k] + expert_bias[k]) * route_scale;
    }
}
`

func sampleGatherTopKSpec() SlotSpec {
	return SlotSpec{
		Name:        "gather_topk",
		Model:       "model_alpha",
		KernelClass: "topk_gather",
		SourceFile:  "gather_topk.cu",
		Entry:       "gather_topk_kernel",
		LaunchConfig: SlotLaunchConfig{
			Grid:          [3]uint32{64, 4, 1},
			Block:         [3]uint32{256, 1, 1},
			SharedMem:     0,
			PDL:           true,
			MaxRegs:       64,
			WarpsPerBlock: 8,
		},
		LaunchBounds: DefaultLaunchBounds(),
		Reference: ReferenceSpec{
			Script:       "ref/gather_topk_ref.py",
			OpName:       "ops.gather_topk",
			GoldenPath:   "ref/goldens/gather_topk.json",
			MaxAbsTol:    1e-3,
			RMSTol:       1e-4,
			ExactIndices: true,
		},
		Shapes: []CaptureShape{
			{Name: "decode_b1_k4", Batch: 1, SeqLen: 1, Hidden: 2048, TopK: 4, Experts: 64, CapturedUS: 9.7, HeldOut: false},
			{Name: "decode_b8_k4", Batch: 8, SeqLen: 1, Hidden: 2048, TopK: 4, Experts: 64, CapturedUS: 11.4, HeldOut: false},
			{Name: "heldout_b16_k4", Batch: 16, SeqLen: 1, Hidden: 2048, TopK: 4, Experts: 64, CapturedUS: 14.8, HeldOut: true},
			{Name: "heldout_b4_s256_k4", Batch: 4, SeqLen: 256, Hidden: 2048, TopK: 4, Experts: 64, CapturedUS: 58.6, HeldOut: true},
		},
		BaselineSource: sampleGatherTopKSource,
		CurrentSource:  sampleGatherTopKSource,
	}
}

func sampleMoERouterSpec() SlotSpec {
	return SlotSpec{
		Name:        "moe_router",
		Model:       "model_beta",
		KernelClass: "moe_router",
		SourceFile:  "moe_router.cu",
		Entry:       "moe_router_kernel",
		LaunchConfig: SlotLaunchConfig{
			Grid:          [3]uint32{32, 1, 1},
			Block:         [3]uint32{128, 1, 1},
			SharedMem:     4096,
			PDL:           true,
			MaxRegs:       64,
			WarpsPerBlock: 4,
		},
		LaunchBounds: DefaultLaunchBounds(),
		Reference: ReferenceSpec{
			Script:       "ref/moe_router_ref.py",
			OpName:       "ops.moe_router",
			GoldenPath:   "ref/goldens/moe_router.json",
			MaxAbsTol:    1e-5,
			RMSTol:       1e-6,
			ExactIndices: true,
		},
		Shapes: []CaptureShape{
			{Name: "decode_b1", Batch: 1, SeqLen: 1, Hidden: 2048, TopK: 8, Experts: 128, HeldOut: false},
			{Name: "heldout_b32", Batch: 32, SeqLen: 1, Hidden: 2048, TopK: 8, Experts: 128, HeldOut: true},
		},
		BaselineSource: sampleMoERouterSource,
		CurrentSource:  sampleMoERouterSource,
	}
}

func registerSampleSlots(t *testing.T, reg *SlotRegistry) {
	t.Helper()
	if err := reg.RegisterSlot(sampleGatherTopKSpec()); err != nil {
		t.Fatalf("RegisterSlot(gather_topk): %v", err)
	}
	if err := reg.RegisterSlot(sampleMoERouterSpec()); err != nil {
		t.Fatalf("RegisterSlot(moe_router): %v", err)
	}
}

func TestSlotRegistryProgrammaticAndDiskLoading(t *testing.T) {
	// Fresh registry starts empty (no hardcoded model-specific built-ins).
	reg, err := NewSlotRegistry(SlotRegistryConfig{
		PodTier: TierKernel,
	})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	if got := len(reg.ListSlots("")); got != 0 {
		t.Fatalf("fresh registry should have 0 built-in slots, got %d", got)
	}

	registerSampleSlots(t, reg)

	all := reg.ListSlots("")
	if len(all) != 2 {
		t.Fatalf("got %d slots, want 2", len(all))
	}
	models := reg.Models()
	if len(models) != 2 || models[0] != "model_alpha" || models[1] != "model_beta" {
		t.Fatalf("unexpected models: %v", models)
	}

	gslot, ok := reg.GetSlot("gather_topk")
	if !ok {
		t.Fatal("missing gather_topk slot")
	}
	if gslot.Model != "model_alpha" || gslot.KernelClass != "topk_gather" {
		t.Fatalf("unexpected metadata: model=%q class=%q", gslot.Model, gslot.KernelClass)
	}
	if gslot.Entry != "gather_topk_kernel" || !strings.Contains(gslot.FixedSignature, "gather_topk_kernel") {
		t.Fatalf("unexpected entry/sig: entry=%q sig=%q", gslot.Entry, gslot.FixedSignature)
	}
	if len(gslot.DevShapes()) != 2 || len(gslot.HeldOutShapes()) != 2 {
		t.Fatalf("gather_topk shapes: dev=%d heldout=%d, want 2 and 2", len(gslot.DevShapes()), len(gslot.HeldOutShapes()))
	}
	if byFile, found := reg.GetSlot("moe_router.cu"); !found || byFile.Name != "moe_router" {
		t.Fatalf("expected GetSlot by source_file to resolve moe_router, got found=%v", found)
	}

	// Filter by model.
	if filtered := reg.ListSlots("model_alpha"); len(filtered) != 1 || filtered[0].Name != "gather_topk" {
		t.Fatalf("model filter model_alpha returned %+v", filtered)
	}
	if filtered := reg.ListSlots("model_beta"); len(filtered) != 1 || filtered[0].Name != "moe_router" {
		t.Fatalf("model filter model_beta returned %+v", filtered)
	}

	// Load custom slot from <slotsDir>/*.slot.json + .cu file.
	slotsDir := t.TempDir()
	customCU := `#include <stdint.h>
extern "C" __global__ void custom_rmsnorm_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}
`
	if err := os.WriteFile(filepath.Join(slotsDir, "custom_rmsnorm.cu"), []byte(customCU), 0o644); err != nil {
		t.Fatalf("write custom cu: %v", err)
	}
	customSpec := SlotSpec{
		Name:        "custom_rmsnorm",
		Model:       "model_alpha",
		KernelClass: "rmsnorm",
		SourceFile:  "custom_rmsnorm.cu",
		Entry:       "custom_rmsnorm_kernel",
		LaunchConfig: SlotLaunchConfig{
			Grid:          [3]uint32{16, 1, 1},
			Block:         [3]uint32{128, 1, 1},
			SharedMem:     1024,
			PDL:           true,
			MaxRegs:       48,
			WarpsPerBlock: 4,
		},
		Reference: ReferenceSpec{
			Script:    "ref/rmsnorm_ref.py",
			OpName:    "ops.rmsnorm",
			MaxAbsTol: 1e-4,
		},
		Shapes: []CaptureShape{
			{Name: "dev_b1", Batch: 1, SeqLen: 1, Hidden: 2048, CapturedUS: 4.2, HeldOut: false},
			{Name: "heldout_b16", Batch: 16, SeqLen: 1, Hidden: 2048, CapturedUS: 8.1, HeldOut: true},
		},
	}
	specBytes, err := json.MarshalIndent(customSpec, "", "  ")
	if err != nil {
		t.Fatalf("marshal custom spec: %v", err)
	}
	if err := os.WriteFile(filepath.Join(slotsDir, "custom_rmsnorm.slot.json"), specBytes, 0o644); err != nil {
		t.Fatalf("write custom slot.json: %v", err)
	}

	diskReg, err := NewSlotRegistry(SlotRegistryConfig{
		SlotsDir: slotsDir,
		PodTier:  TierKernel,
	})
	if err != nil {
		t.Fatalf("NewSlotRegistry(SlotsDir): %v", err)
	}
	loaded, ok := diskReg.GetSlot("custom_rmsnorm")
	if !ok {
		t.Fatal("expected custom_rmsnorm loaded from slotsDir")
	}
	if loaded.FixedSignature == "" || !strings.Contains(loaded.FixedSignature, "custom_rmsnorm_kernel") {
		t.Fatalf("expected derived fixed_signature, got %q", loaded.FixedSignature)
	}
	if len(diskReg.ListSlots("")) != 1 {
		t.Fatalf("expected 1 slot loaded from disk, got %d", len(diskReg.ListSlots("")))
	}
}

func TestValidateLaunchConfig(t *testing.T) {
	bounds := DefaultLaunchBounds()

	valid := []struct {
		name string
		cfg  SlotLaunchConfig
	}{
		{
			name: "typical_pdl",
			cfg: SlotLaunchConfig{
				Grid: [3]uint32{64, 4, 1}, Block: [3]uint32{256, 1, 1},
				SharedMem: 16384, PDL: true, MaxRegs: 64, WarpsPerBlock: 8,
			},
		},
		{
			name: "max_regs_default_zero_and_228kib_smem",
			cfg: SlotLaunchConfig{
				Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1},
				SharedMem: DefaultMaxSharedMemBytes, PDL: false, MaxRegs: 0, WarpsPerBlock: 1,
			},
		},
		{
			name: "max_1024_threads_3d_block",
			cfg: SlotLaunchConfig{
				Grid: [3]uint32{8, 2, 2}, Block: [3]uint32{32, 8, 4},
				SharedMem: 0, PDL: true, MaxRegs: 255, WarpsPerBlock: 32,
			},
		},
	}
	for _, tc := range valid {
		if err := ValidateLaunchConfig(tc.cfg, bounds); err != nil {
			t.Errorf("%s: expected valid, got error: %v", tc.name, err)
		}
	}

	invalid := []struct {
		name string
		cfg  SlotLaunchConfig
	}{
		{"block_x_2048", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{2048, 1, 1}}},
		{"block_product_exceeds_1024", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{64, 32, 1}}},
		{"shared_mem_500000", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, SharedMem: 500000}},
		{"grid_x_zero", SlotLaunchConfig{Grid: [3]uint32{0, 1, 1}, Block: [3]uint32{128, 1, 1}}},
		{"grid_y_zero", SlotLaunchConfig{Grid: [3]uint32{1, 0, 1}, Block: [3]uint32{128, 1, 1}}},
		{"max_regs_999", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, MaxRegs: 999}},
		{"max_regs_below_min", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, MaxRegs: 8}},
		{"non_warp_multiple", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{40, 1, 1}}},
		{"mismatched_warps_per_block", SlotLaunchConfig{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, WarpsPerBlock: 8}},
	}
	for _, tc := range invalid {
		if err := ValidateLaunchConfig(tc.cfg, bounds); !errors.Is(err, ErrInvalidLaunchConfig) {
			t.Errorf("%s: got %v, want ErrInvalidLaunchConfig", tc.name, err)
		}
	}

	noPDL := false
	boundsNoPDL := DefaultLaunchBounds()
	boundsNoPDL.AllowPDL = &noPDL
	err := ValidateLaunchConfig(SlotLaunchConfig{
		Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, PDL: true,
	}, boundsNoPDL)
	if !errors.Is(err, ErrInvalidLaunchConfig) {
		t.Fatalf("expected ErrInvalidLaunchConfig when PDL disallowed, got %v", err)
	}
}

func TestSubmitSlotEditLaunchConfigOnlySkipsRecompile(t *testing.T) {
	watchDir := t.TempDir()
	stateDir := filepath.Join(t.TempDir(), "state")
	tokenPath := filepath.Join(t.TempDir(), "tok")
	tokens, err := NewTokenStore(tokenPath)
	if err != nil {
		t.Fatalf("NewTokenStore: %v", err)
	}
	store, err := NewStore(StoreConfig{
		WatchDir: watchDir,
		StateDir: stateDir,
		PodTier:  TierKernel,
		Tokens:   tokens,
	})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	reg, err := NewSlotRegistry(SlotRegistryConfig{Store: store})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)

	before, ok := reg.GetSlot("gather_topk")
	if !ok {
		t.Fatal("missing gather_topk")
	}

	_, subCh, cancel := store.Bus().Subscribe(0)
	defer cancel()

	// Edit 1: launch-config-only edit -> must skip NVRTC recompile!
	newCfg := SlotLaunchConfig{
		Grid:          [3]uint32{64, 4, 1},
		Block:         [3]uint32{128, 1, 1},
		SharedMem:     4096,
		PDL:           true,
		MaxRegs:       48,
		WarpsPerBlock: 4,
	}
	res1, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:         "gather_topk",
		LaunchConfig: &newCfg,
		Actor:        "agent-opt",
		Intent:       "halve block size and cap regs to 48 for occupancy",
		ActsOn:       []string{"finding-reg-pressure-01"},
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit launch-config-only: %v", err)
	}
	if !res1.RecompileSkipped || !res1.GraphPatchOnly {
		t.Fatalf("expected recompile_skipped=true graph_patch_only=true, got %+v", res1)
	}
	if res1.SourceSHA256 != before.SourceSHA256 {
		t.Fatalf("source_sha256 changed on launch-only edit: got %s, want %s", res1.SourceSHA256, before.SourceSHA256)
	}
	if res1.LaunchConfigSHA256 == before.LaunchConfigSHA256 {
		t.Fatal("expected launch_config_sha256 to change")
	}
	if res1.GenerationID != 1 {
		t.Fatalf("generation_id=%d, want 1", res1.GenerationID)
	}

	cuPath := filepath.Join(watchDir, "gather_topk.cu")
	launchPath := filepath.Join(watchDir, "gather_topk.launch.json")
	cuInfo1, err := os.Stat(cuPath)
	if err != nil {
		t.Fatalf("expected .cu file materialized: %v", err)
	}
	if _, err := os.Stat(launchPath); err != nil {
		t.Fatalf("expected .launch.json written: %v", err)
	}

	select {
	case ev := <-subCh:
		if ev.Type != EventEditSubmitted || ev.Slot != "gather_topk" || ev.GenerationID != 1 {
			t.Fatalf("unexpected SSE event: %+v", ev)
		}
		if ev.Data["recompile_skipped"] != true || ev.Data["model"] != "model_alpha" {
			t.Fatalf("unexpected SSE event data: %+v", ev.Data)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for edit_submitted SSE event")
	}

	// Edit 2: another launch-config-only tweak should NOT touch .cu mtime.
	time.Sleep(15 * time.Millisecond)
	newCfg2 := SlotLaunchConfig{
		Grid:          [3]uint32{128, 4, 1},
		Block:         [3]uint32{512, 1, 1},
		SharedMem:     8192,
		PDL:           true,
		MaxRegs:       64,
		WarpsPerBlock: 16,
	}
	res2, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &newCfg2,
		ExpectedGeneration: res1.GenerationID,
		Actor:              "agent-opt",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit second launch tweak: %v", err)
	}
	if !res2.RecompileSkipped {
		t.Fatalf("expected second launch tweak to skip recompile")
	}
	cuInfo2, err := os.Stat(cuPath)
	if err != nil {
		t.Fatalf("stat .cu: %v", err)
	}
	if !cuInfo2.ModTime().Equal(cuInfo1.ModTime()) {
		t.Fatalf("launch-config-only edit unexpectedly modified .cu mtime: %v -> %v", cuInfo1.ModTime(), cuInfo2.ModTime())
	}

	// Edit 3: actual source edit -> RecompileSkipped must be false.
	editedSource := strings.Replace(before.CurrentSource, "float val = __bfloat162float(src[col]) * weight;", "float val = __fmaf_rn(__bfloat162float(src[col]), weight, 0.0f);", 1)
	res3, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		Source:             editedSource,
		ExpectedGeneration: res2.GenerationID,
		Actor:              "agent-opt",
		Intent:             "use fma intrinsic in gather loop",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit source edit: %v", err)
	}
	if res3.RecompileSkipped {
		t.Fatalf("expected new source edit to require recompile (recompile_skipped=false)")
	}
	if res3.UnifiedDiff == "" || !strings.Contains(res3.UnifiedDiff, "__fmaf_rn") {
		t.Fatalf("expected unified diff showing change, got %q", res3.UnifiedDiff)
	}

	// Edit 4: reverting back to baseline source hits warm compile cache -> RecompileSkipped == true.
	res4, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		Source:             before.BaselineSource,
		ExpectedGeneration: res3.GenerationID,
		Actor:              "agent-opt",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit revert to cached source: %v", err)
	}
	if !res4.RecompileSkipped {
		t.Fatal("expected revert to previously cached source to skip NVRTC recompile")
	}

	// Verify slot_receipts.jsonl exists, contains digests/model/class, and contains zero raw source.
	rawReceipts, err := os.ReadFile(filepath.Join(stateDir, "slot_receipts.jsonl"))
	if err != nil {
		t.Fatalf("read slot_receipts.jsonl: %v", err)
	}
	if strings.Contains(string(rawReceipts), "__fmaf_rn") || strings.Contains(string(rawReceipts), "__global__") {
		t.Fatal("slot_receipts.jsonl leaked raw CUDA source")
	}
	if !strings.Contains(string(rawReceipts), `"model":"model_alpha"`) || !strings.Contains(string(rawReceipts), `"kernel_class":"topk_gather"`) {
		t.Fatalf("slot_receipts.jsonl missing model/kernel_class metadata: %s", string(rawReceipts))
	}
}

func TestSubmitSlotEditSecurityAndSignatureLock(t *testing.T) {
	reg, err := NewSlotRegistry(SlotRegistryConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)
	gslot, _ := reg.GetSlot("gather_topk")

	// 1. Signature lock violation: changed parameter type.
	badSig := strings.Replace(gslot.BaselineSource, "int hidden_dim,", "int64_t hidden_dim,", 1)
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:   "gather_topk",
		Source: badSig,
		Actor:  "agent-a",
	}); !errors.Is(err, ErrSignatureMismatch) {
		t.Fatalf("expected ErrSignatureMismatch on param type change, got %v", err)
	}

	// 2. Signature lock violation: renamed kernel.
	renamed := strings.Replace(gslot.BaselineSource, "gather_topk_kernel", "gather_topk_v2", 1)
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:   "gather_topk",
		Source: renamed,
		Actor:  "agent-a",
	}); !errors.Is(err, ErrSignatureMismatch) {
		t.Fatalf("expected ErrSignatureMismatch on kernel rename, got %v", err)
	}

	// 3. Disallowed #include paths.
	for _, inc := range []string{`#include "/etc/passwd"`, `#include "../secret.h"`, `#include "evil_custom.h"`} {
		badInc := inc + "\n" + gslot.BaselineSource
		if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
			Slot:   "gather_topk",
			Source: badInc,
			Actor:  "agent-a",
		}); !errors.Is(err, ErrInvalidKernelSource) {
			t.Fatalf("include %s: expected ErrInvalidKernelSource, got %v", inc, err)
		}
	}

	// 4. Caller-supplied compiler flags rejected.
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:   "gather_topk",
		Source: gslot.BaselineSource,
		Flags:  []string{"--use_fast_math"},
		Actor:  "agent-a",
	}); !errors.Is(err, ErrForbiddenFlags) {
		t.Fatalf("expected ErrForbiddenFlags, got %v", err)
	}

	// 5. Invalid launch configs rejected.
	badLaunchCases := []SlotLaunchConfig{
		{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{2048, 1, 1}},
		{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, SharedMem: 500000},
		{Grid: [3]uint32{0, 1, 1}, Block: [3]uint32{128, 1, 1}},
		{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}, MaxRegs: 999},
	}
	for i, cfg := range badLaunchCases {
		cfgCopy := cfg
		if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
			Slot:         "gather_topk",
			LaunchConfig: &cfgCopy,
			Actor:        "agent-a",
		}); !errors.Is(err, ErrInvalidLaunchConfig) {
			t.Fatalf("bad launch case %d: expected ErrInvalidLaunchConfig, got %v", i, err)
		}
	}

	// 6. Browser transport (observe ceiling) rejected for edits.
	goodCfg := gslot.LaunchConfig
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:         "gather_topk",
		LaunchConfig: &goodCfg,
		Actor:        "browser:ui",
		Transport:    TransportBrowser,
	}); !errors.Is(err, ErrTierInsufficient) {
		t.Fatalf("expected ErrTierInsufficient for browser transport, got %v", err)
	}
}

func TestSubmitSlotEditCASConflictAndSessionAttachment(t *testing.T) {
	watchDir := t.TempDir()
	stateDir := filepath.Join(t.TempDir(), "state")
	store, err := NewStore(StoreConfig{
		WatchDir: watchDir,
		StateDir: stateDir,
		PodTier:  TierKernel,
	})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	reg, err := NewSlotRegistry(SlotRegistryConfig{Store: store})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)

	// Open session & attempt for actor-a with pre-edit acts_on.
	sid, err := store.SessionStart("actor-a", "optimize moe router", SessionBase{Profile: "gpu-dev"}, TierKernel)
	if err != nil {
		t.Fatalf("SessionStart: %v", err)
	}
	hid, err := store.HypothesisAdd(sid, "actor-a", "warp-parallel top-k beats single-thread", "2x faster router", "p50 worse")
	if err != nil {
		t.Fatalf("HypothesisAdd: %v", err)
	}
	attID, err := store.AttemptBegin(sid, "actor-a", hid, "increase warps per block to 8", "advise-finding-42")
	if err != nil {
		t.Fatalf("AttemptBegin: %v", err)
	}

	_, subCh, cancel := store.Bus().Subscribe(0)
	defer cancel()

	cfgA := SlotLaunchConfig{
		Grid: [3]uint32{32, 1, 1}, Block: [3]uint32{256, 1, 1},
		SharedMem: 4096, PDL: true, MaxRegs: 64, WarpsPerBlock: 8,
	}
	resA, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:         "moe_router",
		LaunchConfig: &cfgA,
		Actor:        "actor-a",
		Intent:       "bump to 8 warps",
		ActsOn:       []string{"advise-finding-42"},
	})
	if err != nil {
		t.Fatalf("actor-a edit 1: %v", err)
	}

	snap, ok := store.SessionRead(sid)
	if !ok || len(snap.Attempts) != 1 || snap.Attempts[0].ID != attID {
		t.Fatalf("expected attached attempt %s, got %+v", attID, snap)
	}
	att := snap.Attempts[0]
	if att.Slot != "moe_router" || att.Result == nil || att.Result.GenerationID != resA.GenerationID {
		t.Fatalf("expected attempt linked to gen %d, got %+v", resA.GenerationID, att)
	}
	if att.Result.Stages["model"] != "model_beta" || att.Result.Stages["recompile_skipped"] != true {
		t.Fatalf("expected slot metadata in attempt stages, got %+v", att.Result.Stages)
	}

	cfgA2 := SlotLaunchConfig{
		Grid: [3]uint32{64, 1, 1}, Block: [3]uint32{256, 1, 1},
		SharedMem: 8192, PDL: true, MaxRegs: 48, WarpsPerBlock: 8,
	}
	resA2, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "moe_router",
		LaunchConfig:       &cfgA2,
		ExpectedGeneration: resA.GenerationID,
		Actor:              "actor-a",
	})
	if err != nil {
		t.Fatalf("actor-a edit 2: %v", err)
	}

	// Actor B attempts CAS with stale ExpectedGeneration.
	cfgB := SlotLaunchConfig{
		Grid: [3]uint32{16, 1, 1}, Block: [3]uint32{128, 1, 1},
		SharedMem: 2048, PDL: false, MaxRegs: 32, WarpsPerBlock: 4,
	}
	_, err = reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "moe_router",
		LaunchConfig:       &cfgB,
		ExpectedGeneration: resA.GenerationID,
		Actor:              "actor-b",
	})
	var conflict *ConflictError
	if !errors.As(err, &conflict) || !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ConflictError, got %v", err)
	}
	if conflict.ExpectedGeneration != resA.GenerationID || conflict.CurrentGeneration != resA2.GenerationID {
		t.Fatalf("unexpected conflict details: %+v", conflict)
	}

	sawConflict := false
	deadline := time.After(2 * time.Second)
	for !sawConflict {
		select {
		case ev := <-subCh:
			if ev.Type == EventConflict && ev.Slot == "moe_router" && ev.Actor == "actor-b" {
				sawConflict = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for conflict SSE event")
		}
	}

	cur, _ := reg.GetSlot("moe_router")
	if cur.CurrentGeneration != resA2.GenerationID || cur.LaunchConfig.Grid[0] != 64 {
		t.Fatalf("conflict mutated slot state: %+v", cur)
	}

	// Race test: 8 concurrent actors submit CAS edits against current generation; exactly 1 wins.
	var wg sync.WaitGroup
	wins := 0
	conflicts := 0
	var countMu sync.Mutex
	targetGen := cur.CurrentGeneration
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			cfg := SlotLaunchConfig{
				Grid: [3]uint32{uint32(32 + idx), 1, 1}, Block: [3]uint32{128, 1, 1},
				SharedMem: 4096, PDL: true, MaxRegs: 64, WarpsPerBlock: 4,
			}
			_, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
				Slot:               "moe_router",
				LaunchConfig:       &cfg,
				ExpectedGeneration: targetGen,
				Actor:              "racer",
			})
			countMu.Lock()
			if err == nil {
				wins++
			} else if errors.Is(err, ErrConflict) {
				conflicts++
			}
			countMu.Unlock()
		}(i)
	}
	wg.Wait()
	if wins != 1 || conflicts != 7 {
		t.Fatalf("expected 1 CAS winner and 7 conflicts, got wins=%d conflicts=%d", wins, conflicts)
	}
}

func TestHeldOutShapesPreservedAcrossEdits(t *testing.T) {
	reg, err := NewSlotRegistry(SlotRegistryConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)

	before, _ := reg.GetSlot("gather_topk")
	wantHeldOut := before.HeldOutShapes()
	if len(wantHeldOut) < 2 {
		t.Fatalf("expected >= 2 held-out shapes, got %d", len(wantHeldOut))
	}

	before.Shapes[0].Name = "mutated_caller_copy"
	before.Shapes = nil

	editedSource := strings.Replace(before.CurrentSource, "int token = blockIdx.x;", "const int token = blockIdx.x;", 1)
	newCfg := SlotLaunchConfig{
		Grid: [3]uint32{128, 4, 1}, Block: [3]uint32{128, 1, 1},
		SharedMem: 2048, PDL: true, MaxRegs: 48, WarpsPerBlock: 4,
	}
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:         "gather_topk",
		Source:       editedSource,
		LaunchConfig: &newCfg,
		Actor:        "agent-opt",
	}); err != nil {
		t.Fatalf("SubmitSlotEdit: %v", err)
	}

	after, _ := reg.GetSlot("gather_topk")
	gotHeldOut := after.HeldOutShapes()
	if len(gotHeldOut) != len(wantHeldOut) {
		t.Fatalf("held-out shape count changed: got %d, want %d", len(gotHeldOut), len(wantHeldOut))
	}
	for i := range wantHeldOut {
		if gotHeldOut[i] != wantHeldOut[i] {
			t.Fatalf("held-out shape %d mutated: got %+v, want %+v", i, gotHeldOut[i], wantHeldOut[i])
		}
	}
	if after.DevShapes()[0].Name == "mutated_caller_copy" {
		t.Fatal("registry failed to deep-copy shapes on GetSlot")
	}
}
