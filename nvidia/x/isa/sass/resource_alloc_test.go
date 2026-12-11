package sass_test

import (
	"errors"
	"math"
	"testing"

	cudaerrors "github.com/tmc/lib/nvidia/x/cuda"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func encodeWithControl(t *testing.T, c cudasass.ControlCode) cudasass.Encoding {
	t.Helper()
	e, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 1}, c, cudasass.SM121a)
	if err != nil {
		t.Fatalf("EncodeControl(%v): %v", c, err)
	}
	return e
}

func TestAllocateCaveResources_BasicAndBarriers(t *testing.T) {
	fn := &cudasass.Function{
		Name:       "scale",
		ELFSection: ".text.scale",
		Instructions: []cudasass.Instruction{
			{
				Address:  0x0,
				Opcode:   "S2R",
				Operands: "R0, SR_TID.X",
				Encoding: encodeWithControl(t, cudasass.ControlCode{
					Stall:        1,
					Yield:        true,
					WriteBarrier: 0,
					ReadBarrier:  cudasass.NoBarrier,
				}),
			},
			{
				Address:   0x10,
				Predicate: "@P0",
				Opcode:    "EXIT",
				Encoding: encodeWithControl(t, cudasass.ControlCode{
					Stall:        5,
					Yield:        true,
					WriteBarrier: cudasass.NoBarrier,
					ReadBarrier:  cudasass.NoBarrier,
					WaitMask:     1 << 2,
				}),
			},
			{
				Address:  0x20,
				Opcode:   "LDG.E.64",
				Operands: "R2, desc[UR4][R0.64+0x10]",
				Encoding: encodeWithControl(t, cudasass.ControlCode{
					Stall:        2,
					Yield:        true,
					WriteBarrier: 1,
					ReadBarrier:  3,
				}),
			},
			{
				Address: 0x30,
				Opcode:  "EXIT",
				Encoding: encodeWithControl(t, cudasass.ControlCode{
					Stall:        5,
					Yield:        true,
					WriteBarrier: cudasass.NoBarrier,
					ReadBarrier:  cudasass.NoBarrier,
				}),
			},
		},
	}

	res, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 16,
		NeedGPRs:     3,
		NeedPreds:    1,
		NeedUGPRs:    2,
		NeedBarriers: 2,
	})
	if err != nil {
		t.Fatalf("AllocateCaveResources: %v", err)
	}

	if res.EntryAddress != 0x0 {
		t.Errorf("EntryAddress = %#x, want 0x0", res.EntryAddress)
	}
	if len(res.ExitSites) != 2 {
		t.Fatalf("len(ExitSites) = %d, want 2", len(res.ExitSites))
	}
	if res.ExitSites[0].Address != 0x10 || res.ExitSites[0].Predicate != "@P0" {
		t.Errorf("ExitSites[0] = %+v, want addr 0x10 pred @P0", res.ExitSites[0])
	}
	if res.ExitSites[1].Address != 0x30 || res.ExitSites[1].Predicate != "" {
		t.Errorf("ExitSites[1] = %+v, want addr 0x30 unpredicated", res.ExitSites[1])
	}

	if res.MaxUsedGPR != 3 {
		t.Errorf("MaxUsedGPR = %d, want 3 (R2.64 -> R2, R3)", res.MaxUsedGPR)
	}
	if res.NewAttrRegCount != 19 {
		t.Errorf("NewAttrRegCount = %d, want 19", res.NewAttrRegCount)
	}
	wantGPRs := []cudasass.Register{
		{Class: cudasass.GPR, Num: 16},
		{Class: cudasass.GPR, Num: 17},
		{Class: cudasass.GPR, Num: 18},
	}
	if len(res.AllocatedGPRs) != 3 {
		t.Fatalf("AllocatedGPRs = %v, want %v", res.AllocatedGPRs, wantGPRs)
	}
	for i, g := range wantGPRs {
		if res.AllocatedGPRs[i] != g {
			t.Errorf("AllocatedGPRs[%d] = %v, want %v", i, res.AllocatedGPRs[i], g)
		}
	}

	if res.PredSpill != nil {
		t.Errorf("PredSpill = %+v, want nil when P1..P6 are free", res.PredSpill)
	}
	if len(res.AllocatedPreds) != 1 || res.AllocatedPreds[0] != (cudasass.Register{Class: cudasass.Pred, Num: 1}) {
		t.Errorf("AllocatedPreds = %v, want [P1]", res.AllocatedPreds)
	}

	// UR4 and UR5 are used by desc[UR4], so UR0 and UR1 should be allocated.
	wantUGPRs := []cudasass.Register{
		{Class: cudasass.UGPR, Num: 0},
		{Class: cudasass.UGPR, Num: 1},
	}
	if len(res.AllocatedUGPRs) != 2 || res.AllocatedUGPRs[0] != wantUGPRs[0] || res.AllocatedUGPRs[1] != wantUGPRs[1] {
		t.Errorf("AllocatedUGPRs = %v, want %v", res.AllocatedUGPRs, wantUGPRs)
	}

	// Barriers 0, 1, 2, 3 are used; 4 and 5 should be free and allocated.
	if !res.BarriersScanned {
		t.Error("BarriersScanned = false, want true")
	}
	if len(res.FreeBarriers) != 2 || res.FreeBarriers[0] != 4 || res.FreeBarriers[1] != 5 {
		t.Errorf("FreeBarriers = %v, want [4 5]", res.FreeBarriers)
	}
	if len(res.AllocatedBarriers) != 2 || res.AllocatedBarriers[0] != 4 || res.AllocatedBarriers[1] != 5 {
		t.Errorf("AllocatedBarriers = %v, want [4 5]", res.AllocatedBarriers)
	}
}

func TestAllocateCaveResources_PredicateSpillPlan(t *testing.T) {
	// Use all P0..P6 across the function.
	fn := &cudasass.Function{
		Name: "all_preds",
		Instructions: []cudasass.Instruction{
			{Address: 0x0, Opcode: "ISETP.EQ.AND", Operands: "P0, P1, R0, RZ, PT"},
			{Address: 0x10, Opcode: "ISETP.NE.AND", Operands: "P2, P3, R1, RZ, PT"},
			{Address: 0x20, Opcode: "ISETP.LT.AND", Operands: "P4, P5, R2, RZ, PT"},
			{Address: 0x30, Predicate: "@P6", Opcode: "MOV", Operands: "R3, RZ"},
			{Address: 0x40, Opcode: "EXIT"},
		},
	}

	res, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 16,
		NeedGPRs:     2,
		NeedPreds:    1,
	})
	if err != nil {
		t.Fatalf("AllocateCaveResources: %v", err)
	}

	if len(res.FreePreds) != 0 {
		t.Fatalf("FreePreds = %v, want empty", res.FreePreds)
	}
	if res.PredSpill == nil || !res.PredSpill.Required {
		t.Fatalf("PredSpill = %+v, want Required=true", res.PredSpill)
	}
	if res.PredSpill.SaveGPR != (cudasass.Register{Class: cudasass.GPR, Num: 18}) {
		t.Errorf("SaveGPR = %v, want R18", res.PredSpill.SaveGPR)
	}
	if res.NewAttrRegCount != 19 {
		t.Errorf("NewAttrRegCount = %d, want 19 (2 cave GPRs + 1 SaveGPR)", res.NewAttrRegCount)
	}
	if res.PredSpill.Mask != 0x1 {
		t.Errorf("Mask = %#x, want 0x1", res.PredSpill.Mask)
	}
	if res.PredSpill.SpillInst.Opcode != "P2R" || res.PredSpill.RestoreInst.Opcode != "R2P" {
		t.Errorf("Spill/Restore opcodes = %s/%s, want P2R/R2P",
			res.PredSpill.SpillInst.Opcode, res.PredSpill.RestoreInst.Opcode)
	}
}

func TestAllocateCaveResources_RefusesPastArchLimit255(t *testing.T) {
	fn := &cudasass.Function{
		Name: "heavy",
		Instructions: []cudasass.Instruction{
			{Address: 0x0, Opcode: "MOV", Operands: "R253, RZ"},
			{Address: 0x10, Opcode: "EXIT"},
		},
	}

	// AttrRegCount=254 + 2 GPRs -> 256 > 255: must refuse.
	if _, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 254,
		NeedGPRs:     2,
	}); err == nil {
		t.Fatal("expected error when GPR allocation exceeds 255")
	}

	// AttrRegCount=254 + 1 GPR -> 255: allowed.
	res, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 254,
		NeedGPRs:     1,
	})
	if err != nil {
		t.Fatalf("unexpected error at exact limit 255: %v", err)
	}
	if res.NewAttrRegCount != 255 {
		t.Errorf("NewAttrRegCount = %d, want 255", res.NewAttrRegCount)
	}

	// Even if AttrRegCount=254 + 1 GPR fits, needing a predicate spill GPR pushes to 256: must refuse.
	allPredFn := &cudasass.Function{
		Name: "heavy_preds",
		Instructions: []cudasass.Instruction{
			{Address: 0x0, Opcode: "ISETP.EQ.AND", Operands: "P0, P1, R0, RZ, PT"},
			{Address: 0x10, Opcode: "ISETP.NE.AND", Operands: "P2, P3, R1, RZ, PT"},
			{Address: 0x20, Opcode: "ISETP.LT.AND", Operands: "P4, P5, R2, RZ, PT"},
			{Address: 0x30, Predicate: "@P6", Opcode: "EXIT"},
		},
	}
	if _, err := cudasass.AllocateCaveResources(allPredFn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 254,
		NeedGPRs:     1,
		NeedPreds:    1,
	}); err == nil {
		t.Fatal("expected error when predicate spill GPR pushes total past 255")
	}
}

func TestAllocateCaveResources_RefusesUnsupportedArch(t *testing.T) {
	fn := &cudasass.Function{Name: "k"}
	for _, arch := range []cudasass.Arch{"", "sm_90"} {
		_, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
			Arch:         arch,
			AttrRegCount: 32,
		})
		if !errors.Is(err, cudaerrors.ErrUnsupported) {
			t.Errorf("AllocateCaveResources(%q) err = %v, want wrapping ErrUnsupported", arch, err)
		}
		if _, err := cudasass.EstimateOccupancyDelta(arch, 32, 36, 256, 0); !errors.Is(err, cudaerrors.ErrUnsupported) {
			t.Errorf("EstimateOccupancyDelta(%q) err = %v, want wrapping ErrUnsupported", arch, err)
		}
	}
}

func TestAllocateCaveResources_UnclassifiedOpcodeAndSinks(t *testing.T) {
	fn := &cudasass.Function{
		Name: "unclassified",
		Instructions: []cudasass.Instruction{
			{Address: 0x0, Predicate: "@P2", Opcode: "HMMA.16816.F16", Operands: "R10, R12, R14, RZ"},
			{Address: 0x10, Opcode: "EXIT", Operands: "URZ, PT"},
		},
	}

	res, err := cudasass.AllocateCaveResources(fn, cudasass.CaveAllocRequest{
		Arch:         cudasass.SM121a,
		AttrRegCount: 8,
		NeedGPRs:     2,
		NeedPreds:    1,
		NeedUGPRs:    1,
	})
	if err != nil {
		t.Fatalf("AllocateCaveResources: %v", err)
	}
	// MaxUsedGPR is 14 (from R14), not 255 (RZ). Even though AttrRegCount=8,
	// allocation starts above max(AttrRegCount, MaxUsedGPR+1) = 15.
	if res.MaxUsedGPR != 14 {
		t.Errorf("MaxUsedGPR = %d, want 14", res.MaxUsedGPR)
	}
	if res.AllocatedGPRs[0] != (cudasass.Register{Class: cudasass.GPR, Num: 15}) {
		t.Errorf("AllocatedGPRs[0] = %v, want R15", res.AllocatedGPRs[0])
	}
	if res.NewAttrRegCount != 17 {
		t.Errorf("NewAttrRegCount = %d, want 17", res.NewAttrRegCount)
	}
}

func TestEstimateOccupancyDelta_SM121a(t *testing.T) {
	// Within the same 8-register granule (34 -> 40 regs/thread, 256 threads/block):
	// 40*32 = 1280 regs/warp; 65536 / (8*1280) = 6 blocks = 48 warps = 100%.
	same, err := cudasass.EstimateOccupancyDelta(cudasass.SM121a, 34, 40, 256, 1024)
	if err != nil {
		t.Fatalf("EstimateOccupancyDelta(34->40): %v", err)
	}
	if same.DeltaWarps != 0 || same.DeltaBlocks != 0 || same.DeltaOccupancy != 0 {
		t.Errorf("34->40 delta = %+v, want zero delta", same)
	}
	if same.Before.TheoreticalWarps != 48 || math.Abs(same.Before.Occupancy-1.0) > 1e-6 {
		t.Errorf("34->40 Before = %+v, want 48 warps, 1.0 occupancy", same.Before)
	}

	// Crossing 8-register granule (40 -> 42 regs/thread, 256 threads/block):
	// 42*32 = 1344 -> aligned to 1536 regs/warp; 65536 / (8*1536) = 5 blocks = 40 warps.
	drop, err := cudasass.EstimateOccupancyDelta(cudasass.SM121a, 40, 42, 256, 1024)
	if err != nil {
		t.Fatalf("EstimateOccupancyDelta(40->42): %v", err)
	}
	if drop.Before.TheoreticalWarps != 48 || drop.After.TheoreticalWarps != 40 {
		t.Errorf("warps %d -> %d, want 48 -> 40", drop.Before.TheoreticalWarps, drop.After.TheoreticalWarps)
	}
	if drop.DeltaWarps != -8 || drop.DeltaBlocks != -1 {
		t.Errorf("delta = (%d warps, %d blocks), want (-8, -1)", drop.DeltaWarps, drop.DeltaBlocks)
	}
	if math.Abs(drop.DeltaOccupancy-(-8.0/48.0)) > 1e-6 {
		t.Errorf("DeltaOccupancy = %v, want %v", drop.DeltaOccupancy, -8.0/48.0)
	}
}
