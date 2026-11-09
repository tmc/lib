package cudalowering_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudalayer"
	"github.com/tmc/lib/nvidia/x/cudalowering"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestAttributeRegionSASS(t *testing.T) {
	validTrace := &iket.Trace{
		StringTable: []string{"alu_epilogue", "barrier_wait", "dma_load", "mma_main", "spilled_loop"},
		LocationTable: []iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{CTAID: [3]int{0, 0, 0}, WarpID: 1},
		},
		Launches: []iket.Launch{
			{
				KernelName: "flash_attn_fwd",
				GridDimX:   4, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges: []iket.Range{
					{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 1200, RangeNameIdx: 2}, // dma_load (200ns)
					{WarpLocIdxs: []int{0}, StartTs: 1200, EndTs: 1300, RangeNameIdx: 1}, // barrier_wait (100ns)
					{WarpLocIdxs: []int{1}, StartTs: 1300, EndTs: 2100, RangeNameIdx: 3}, // mma_main (800ns)
					{WarpLocIdxs: []int{1}, StartTs: 2100, EndTs: 2900, RangeNameIdx: 3}, // mma_main (800ns)
					{WarpLocIdxs: []int{1}, StartTs: 2900, EndTs: 4900, RangeNameIdx: 4}, // spilled_loop (2000ns)
					{WarpLocIdxs: []int{1}, StartTs: 4900, EndTs: 6900, RangeNameIdx: 4}, // spilled_loop (2000ns)
					{WarpLocIdxs: []int{1}, StartTs: 6900, EndTs: 8900, RangeNameIdx: 4}, // spilled_loop (2000ns)
					{WarpLocIdxs: []int{1}, StartTs: 8900, EndTs: 9150, RangeNameIdx: 0}, // alu_epilogue (250ns)
				},
			},
		},
	}

	tests := []struct {
		name       string
		trace      *iket.Trace
		regionSASS map[string]string
		want       []cudalowering.RegionSASSAttribution
		wantErr    bool
	}{
		{
			name:  "nil_trace",
			trace: nil,
			regionSASS: map[string]string{
				"mma_main": "HMMA.16816.F32 R0, R4, R8, R0;",
			},
			wantErr: true,
		},
		{
			name:       "empty_region_sass",
			trace:      validTrace,
			regionSASS: nil,
			wantErr:    true,
		},
		{
			name:  "unmatched_regions",
			trace: validTrace,
			regionSASS: map[string]string{
				"nonexistent": "FFMA R0, R1, R2, R3;",
			},
			wantErr: true,
		},
		{
			name:  "empty_sass_snippet",
			trace: validTrace,
			regionSASS: map[string]string{
				"mma_main": "   // comment only\n.L_x_0:\n",
			},
			wantErr: true,
		},
		{
			name:  "all_bound_classes",
			trace: validTrace,
			regionSASS: map[string]string{
				"alu_epilogue": `
					/*0000*/ FFMA R0, R1, R2, R3 ;
					/*0010*/ FMUL R4, R0, R5 ;
					/*0020*/ MUFU.EX2 R6, R4 ;
					/*0030*/ IADD3 R7, R7, 0x1, RZ ;
				`,
				"barrier_wait": `
					/*0040*/ DEPBAR.LE SB0, 0x0 ;
					/*0050*/ BAR.SYNC 0x0 ;
					/*0060*/ BSYNC B0 ;
					/*0070*/ WARPSYNC 0xffffffff ;
				`,
				"dma_load": `
					/*0080*/ UTMALDG.2D [UR4], [R2] ;
					/*0090*/ LDGSTS.E.BYPASS.128 [R8], [R4.64] ;
					/*00a0*/ LDG.E.128 R12, [R6.64] ;
					/*00b0*/ STS.128 [R10], R12 ;
					/*00c0*/ IADD3 R6, R6, 0x80, RZ ;
				`,
				"mma_main": `
					/*0100*/ LDSM.16.M88.4 R4, [R8] ;
					/*0110*/ HMMA.16816.F32 R16, R4, R8, R16 ;
					/*0120*/ HMMA.16816.F32 R20, R4, R10, R20 ;
					/*0130*/ UTMMA.16816 [UR0], R4, R8 ;
				`,
				"spilled_loop": `
					/*0200*/ STL.64 [R1+0x10], R8 ;
					/*0210*/ FFMA R0, R2, R3, R0 ;
					/*0220*/ @P0 LDL.64 R8, [R1+0x10] ;
					/*0230*/ LDG.E R4, [R6.64] ;
				`,
			},
			want: []cudalowering.RegionSASSAttribution{
				{
					Region:      "alu_epilogue",
					Invocations: 1,
					TotalDurNs:  250,
					TotalInsts:  4,
					BoundClass:  "alu",
				},
				{
					Region:       "barrier_wait",
					Invocations:  1,
					TotalDurNs:   100,
					TotalInsts:   4,
					BarrierInsts: 4,
					BoundClass:   "barrier_heavy",
				},
				{
					Region:         "dma_load",
					Invocations:    1,
					TotalDurNs:     200,
					TotalInsts:     5,
					GlobalMemInsts: 3,
					SharedMemInsts: 1,
					BoundClass:     "memory_io",
				},
				{
					Region:          "mma_main",
					Invocations:     2,
					TotalDurNs:      1600,
					TotalInsts:      4,
					TensorCoreInsts: 3,
					SharedMemInsts:  1,
					BoundClass:      "tensor_core",
				},
				{
					Region:          "spilled_loop",
					Invocations:     3,
					TotalDurNs:      6000,
					TotalInsts:      4,
					GlobalMemInsts:  1,
					LocalSpillInsts: 2,
					DynamicSpillOps: 6,
					BoundClass:      "spill_bound",
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cudalowering.AttributeRegionSASS(tc.trace, tc.regionSASS)
			if (err != nil) != tc.wantErr {
				t.Fatalf("AttributeRegionSASS() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("AttributeRegionSASS() =\n%#v\nwant:\n%#v", got, tc.want)
			}
		})
	}
}

func ExampleAttributeRegionSASS() {
	trace := &iket.Trace{
		StringTable: []string{"gemm_mainloop", "spill_epilogue"},
		LocationTable: []iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "sm90_gemm",
				GridDimX:   1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges: []iket.Range{
					{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 1800, RangeNameIdx: 0},
					{WarpLocIdxs: []int{0}, StartTs: 1800, EndTs: 2600, RangeNameIdx: 0},
					{WarpLocIdxs: []int{0}, StartTs: 2600, EndTs: 3500, RangeNameIdx: 1},
				},
			},
		},
	}

	regionSASS := map[string]string{
		"gemm_mainloop": `
			/*0000*/ LDSM.16.M88.4 R4, [R8];
			/*0010*/ HMMA.16816.F32 R16, R4, R12, R16;
			/*0020*/ HMMA.16816.F32 R20, R4, R14, R20;
		`,
		"spill_epilogue": `
			/*0100*/ STL.E.64 [R1+0x20], R16;
			/*0110*/ LDL.E.64 R16, [R1+0x20];
			/*0120*/ STG.E.128 [R2.64], R16;
		`,
	}

	attrs, err := cudalowering.AttributeRegionSASS(trace, regionSASS)
	if err != nil {
		panic(err)
	}
	for _, a := range attrs {
		fmt.Printf("%s: calls=%d dur=%dns insts=%d tc=%d spill=%d dyn_spill=%d class=%s\n",
			a.Region, a.Invocations, a.TotalDurNs, a.TotalInsts, a.TensorCoreInsts, a.LocalSpillInsts, a.DynamicSpillOps, a.BoundClass)
	}
	// Output:
	// gemm_mainloop: calls=2 dur=1600ns insts=3 tc=2 spill=0 dyn_spill=0 class=tensor_core
	// spill_epilogue: calls=1 dur=900ns insts=3 tc=0 spill=2 dyn_spill=2 class=spill_bound
}

// Verbatim nvdisasm V13.4.49 (-c) SASS slices from compiling
// cudalayer.InstrumentDecoderKernelSource({Dim: 16, Threads: 32, Epsilon: 1e-5})
// with nvcc V13.4.59 -std=c++17 -arch=sm_121a --use_fast_math -cubin.
const (
	decoderLayerHeaderSASS = `
	.target	sm_121a
	.elftype	@"ET_EXEC"
//--------------------- .text.InstrumentedDecoderLayer --------------------------
	.section	.text.InstrumentedDecoderLayer,"ax",@progbits
	.align	128
        .global         InstrumentedDecoderLayer
        .type           InstrumentedDecoderLayer,@function
InstrumentedDecoderLayer:
.text.InstrumentedDecoderLayer:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0050*/                   S2R R11, SR_TID.X ;
        /*0070*/                   S2R R6, SR_TID.Z ;
        /*0090*/                   S2UR UR5, SR_CgaCtaId ;
        /*0230*/                   S2R R13, SR_TID.Y ;
.L_x_89:
`

	decoderStageRMSNormSASS = `
        /*0520*/                   CS2R R6, SR_GLOBALTIMERLO ;
        /*0530*/                   IMAD.WIDE.U32 R16, R11, 0x4, R30 ;
        /*05f0*/                   LDG.E.CONSTANT R4, desc[UR8][R16.64] ;
        /*0620*/                   FFMA.FTZ R37, R4, R4, RZ ;
        /*06c0*/                   BSYNC.RECONVERGENT B1 ;
        /*0850*/                   BSYNC.RECONVERGENT B0 ;
        /*0860*/                   S2UR UR12, SR_CgaCtaId ;
        /*0890*/                   STS [R14], R37 ;
        /*08b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0920*/              @!P0 LDS R22, [R14] ;
        /*0950*/              @!P0 FADD.FTZ R25, R5, R22 ;
        /*0960*/              @!P0 STS [R14], R25 ;
        /*0970*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*09a0*/                   LDS R4, [R32] ;
        /*0a10*/                   MUFU.RSQ R22, R4 ;
        /*0a70*/                   LDG.E.CONSTANT R17, desc[UR8][R16.64] ;
        /*0af0*/                   FMUL.FTZ R24, R17, R22 ;
        /*0b10*/                   STS [R27], R24 ;
        /*0f10*/                   BSYNC.RECONVERGENT B0 ;
        /*0f20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0f50*/                   CS2UR UR12, SR_GLOBALTIMERLO ;
        /*0f60*/                   ISETP.LT.U64.AND P0, PT, R6, UR12, PT ;
        /*1020*/                   S2R R4, SR_VIRTUALSMID ;
        /*1040*/                   S2R R20, SR_LANEID ;
        /*11d0*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*11f0*/                   S2R R26, SR_LTMASK ;
        /*12c0*/                   MOV R20, 0x1 ;
        /*12d0*/                   MOV R21, 0x4c414553 ;
        /*1340*/                   STG.E.64 desc[UR8][R16.64+0x20], R6 ;
        /*1360*/                   STG.E.64 desc[UR8][R16.64+0x28], R18 ;
        /*1380*/                   STG.E desc[UR8][R16.64+0x38], R5 ;
        /*1390*/                   MEMBAR.SC.SYS ;
        /*13a0*/                   ERRBAR;
        /*13b0*/                   CGAERRBAR ;
        /*13d0*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R21 ;
.L_x_14:
        /*1440*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*14f0*/                   S2R R16, SR_VIRTUALSMID ;
        /*1510*/                   S2R R22, SR_LANEID ;
        /*16a0*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R22, desc[UR8][R22.64+0x20], R24 ;
        /*16c0*/                   S2R R34, SR_LTMASK ;
        /*1790*/                   MOV R21, 0x4c414553 ;
        /*1810*/                   STG.E.64 desc[UR8][R18.64+0x20], R6 ;
        /*1820*/                   STG.E.64 desc[UR8][R18.64+0x28], R4 ;
        /*1840*/                   STG.E desc[UR8][R18.64+0x38], R20 ;
        /*1850*/                   MEMBAR.SC.SYS ;
        /*1860*/                   ERRBAR;
        /*1870*/                   CGAERRBAR ;
        /*1890*/                   STG.E.STRONG.SYS desc[UR8][R18.64+0x3c], R21 ;
`

	decoderStageQKVSASS = `
        /*1910*/                   CS2R R36, SR_GLOBALTIMERLO ;
        /*1950*/                   LDS.128 R4, [R32+0x80] ;
        /*1980*/                   LDS.128 R16, [R32+0x90] ;
        /*19f0*/                   LDG.E.CONSTANT R41, desc[UR8][R42.64] ;
        /*1a90*/                   FFMA.FTZ R46, R4, R41, RZ ;
        /*2080*/                   STS [R42], R49 ;
        /*2090*/                   STG.E desc[UR8][R40.64], R45 ;
        /*20d0*/                   STG.E desc[UR8][R38.64], R43 ;
        /*2100*/                   BSYNC.RECONVERGENT B0 ;
        /*2110*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2140*/                   CS2UR UR12, SR_GLOBALTIMERLO ;
        /*2150*/                   ISETP.LT.U64.AND P0, PT, R36, UR12, PT ;
        /*2210*/                   S2R R4, SR_VIRTUALSMID ;
        /*2230*/                   S2R R18, SR_LANEID ;
        /*23c0*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R18, desc[UR8][R18.64+0x20], R20 ;
        /*23e0*/                   S2R R24, SR_LTMASK ;
        /*24b0*/                   MOV R18, 0x2 ;
        /*24c0*/                   MOV R19, 0x4c414553 ;
        /*2530*/                   STG.E.64 desc[UR8][R6.64+0x20], R36 ;
        /*2550*/                   STG.E.64 desc[UR8][R6.64+0x28], R16 ;
        /*2570*/                   STG.E desc[UR8][R6.64+0x38], R5 ;
        /*2580*/                   MEMBAR.SC.SYS ;
        /*2590*/                   ERRBAR;
        /*25a0*/                   CGAERRBAR ;
        /*25c0*/                   STG.E.STRONG.SYS desc[UR8][R6.64+0x3c], R19 ;
.L_x_20:
        /*2630*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*26e0*/                   S2R R6, SR_VIRTUALSMID ;
        /*2700*/                   S2R R20, SR_LANEID ;
        /*2890*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R22, desc[UR8][R22.64+0x20], R24 ;
        /*28b0*/                   S2R R38, SR_LTMASK ;
        /*29a0*/                   MOV R18, 0x2 ;
        /*29b0*/                   MOV R19, 0x4c414553 ;
        /*2a00*/                   STG.E.64 desc[UR8][R16.64+0x20], R36 ;
        /*2a10*/                   STG.E.64 desc[UR8][R16.64+0x28], R4 ;
        /*2a30*/                   STG.E desc[UR8][R16.64+0x38], R18 ;
        /*2a40*/                   MEMBAR.SC.SYS ;
        /*2a50*/                   ERRBAR;
        /*2a60*/                   CGAERRBAR ;
        /*2a80*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R19 ;
`

	decoderStageRoPESASS = `
        /*2ae0*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*2b80*/                   LDG.E R27, desc[UR8][R6.64+0x4] ;
        /*2b90*/                   LDG.E R26, desc[UR8][R6.64] ;
        /*2c10*/                   MUFU.EX2 R21, -R21 ;
        /*2c20*/                   LDS.64 R18, [R25] ;
        /*2c50*/                   MUFU.SIN R24, R36 ;
        /*2c60*/                   MUFU.COS R23, R36 ;
        /*2ca0*/                   FFMA.FTZ R20, R23, R18.reuse, -R20 ;
        /*2cc0*/                   STS.64 [R25], R20 ;
        /*2d10*/                   STG.E desc[UR8][R6.64], R37 ;
        /*2d20*/                   STG.E desc[UR8][R6.64+0x4], R27 ;
        /*37b0*/                   BSYNC.RECONVERGENT B0 ;
        /*37c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*37f0*/                   CS2UR UR12, SR_GLOBALTIMERLO ;
        /*38c0*/                   S2R R6, SR_VIRTUALSMID ;
        /*38e0*/                   S2R R20, SR_LANEID ;
        /*3a70*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*3a90*/                   S2R R26, SR_LTMASK ;
        /*3b60*/                   MOV R20, 0x3 ;
        /*3b70*/                   MOV R21, 0x4c414553 ;
        /*3be0*/                   STG.E.64 desc[UR8][R16.64+0x20], R4 ;
        /*3bf0*/                   STG.E.64 desc[UR8][R16.64+0x28], R18 ;
        /*3c20*/                   STG.E desc[UR8][R16.64+0x38], R5 ;
        /*3c30*/                   MEMBAR.SC.SYS ;
        /*3c40*/                   ERRBAR;
        /*3c50*/                   CGAERRBAR ;
        /*3c70*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R21 ;
.L_x_28:
        /*3ce0*/                   CS2R R6, SR_GLOBALTIMERLO ;
        /*3d90*/                   S2R R16, SR_VIRTUALSMID ;
        /*3db0*/                   S2R R22, SR_LANEID ;
        /*3f40*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R24, desc[UR8][R24.64+0x20], R26 ;
        /*3f60*/                   S2R R36, SR_LTMASK ;
        /*4050*/                   MOV R20, 0x3 ;
        /*4060*/                   MOV R21, 0x4c414553 ;
        /*40b0*/                   STG.E.64 desc[UR8][R18.64+0x20], R4 ;
        /*40c0*/                   STG.E.64 desc[UR8][R18.64+0x28], R6 ;
        /*40e0*/                   STG.E desc[UR8][R18.64+0x38], R20 ;
        /*40f0*/                   MEMBAR.SC.SYS ;
        /*4100*/                   ERRBAR;
        /*4110*/                   CGAERRBAR ;
        /*4130*/                   STG.E.STRONG.SYS desc[UR8][R18.64+0x3c], R21 ;
`

	decoderStageAttnSASS = `
        /*4180*/                   CS2UR UR14, SR_GLOBALTIMERLO ;
        /*41c0*/                   LDS.128 R4, [R32+0xc0] ;
        /*41f0*/                   LDS.128 R16, [R32+0xd0] ;
        /*4250*/                   LDG.E R41, desc[UR8][R34.64] ;
        /*42f0*/                   FFMA.FTZ R46, R4, R41, RZ ;
        /*44b0*/                   STS [R38], R43 ;
        /*44e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*4540*/                   LDS R4, [R37] ;
        /*4620*/                   MUFU.EX2 R20, R19 ;
        /*4640*/                   STS [R36], R20 ;
        /*6930*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6990*/                   LDS R37, [R35] ;
        /*69b0*/                   LDG.E R36, desc[UR8][R30.64] ;
        /*69d0*/                   FFMA.FTZ R38, R37, R36, R38 ;
        /*75b0*/                   STS [R34], R38 ;
        /*7600*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*7630*/                   CS2UR UR12, SR_GLOBALTIMERLO ;
        /*7700*/                   S2R R4, SR_VIRTUALSMID ;
        /*7720*/                   S2R R18, SR_LANEID ;
        /*78b0*/               @P0 ATOMG.E.ADD.64.STRONG.GPU PT, R18, desc[UR8][R18.64+0x20], R20 ;
        /*78d0*/                   S2R R24, SR_LTMASK ;
        /*79b0*/                   MOV R20, 0x4 ;
        /*79f0*/                   MOV R21, 0x4c414553 ;
        /*7a40*/                   STG.E.64 desc[UR8][R6.64+0x20], R18 ;
        /*7a60*/                   STG.E.64 desc[UR8][R6.64+0x28], R16 ;
        /*7a80*/                   STG.E desc[UR8][R6.64+0x38], R5 ;
        /*7a90*/                   MEMBAR.SC.SYS ;
        /*7aa0*/                   ERRBAR;
        /*7ab0*/                   CGAERRBAR ;
        /*7ad0*/                   STG.E.STRONG.SYS desc[UR8][R6.64+0x3c], R21 ;
.L_x_64:
        /*7b40*/                   CS2R R6, SR_GLOBALTIMERLO ;
        /*7bf0*/                   S2R R4, SR_VIRTUALSMID ;
        /*7c10*/                   S2R R20, SR_LANEID ;
        /*7da0*/               @P0 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*7dc0*/                   S2R R26, SR_LTMASK ;
        /*7e90*/                   MOV R20, 0x4 ;
        /*7ea0*/                   MOV R21, 0x4c414553 ;
        /*7f20*/                   STG.E.64 desc[UR8][R16.64+0x28], R6 ;
        /*7f40*/                   STG.E.64 desc[UR8][R16.64+0x20], R18 ;
        /*7f50*/                   STG.E desc[UR8][R16.64+0x38], R20 ;
        /*7f60*/                   MEMBAR.SC.SYS ;
        /*7f70*/                   ERRBAR;
        /*7f80*/                   CGAERRBAR ;
        /*7fa0*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R21 ;
`

	decoderStageOProjSASS = `
        /*8000*/                   CS2R R32, SR_GLOBALTIMERLO ;
        /*8060*/                   LDS.128 R4, [R34+0x100] ;
        /*80e0*/                   LDG.E.CONSTANT R51, desc[UR8][R34.64] ;
        /*8100*/                   LDG.E.CONSTANT R44, desc[UR8][R36.64] ;
        /*81d0*/                   FFMA.FTZ R44, R4, R44, R51 ;
        /*8320*/                   STS [R35], R46 ;
        /*83b0*/                   STS [R14], R39 ;
        /*83c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*8420*/              @!P0 LDS R6, [R14] ;
        /*8450*/              @!P0 FADD.FTZ R7, R5, R6 ;
        /*8460*/              @!P0 STS [R14], R7 ;
        /*8470*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*84a0*/                   LDS R4, [UR16] ;
        /*8510*/                   MUFU.RSQ R4, R4 ;
        /*8570*/                   LDG.E.CONSTANT R16, desc[UR8][R6.64] ;
        /*85d0*/                   LDS R15, [R5] ;
        /*8600*/                   FMUL.FTZ R15, R4, R15 ;
        /*8630*/                   STS [R17], R16 ;
        /*8ae0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*8b10*/                   CS2UR UR12, SR_GLOBALTIMERLO ;
        /*8be0*/                   S2R R4, SR_VIRTUALSMID ;
        /*8c00*/                   S2R R18, SR_LANEID ;
        /*8d90*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R18, desc[UR8][R18.64+0x20], R20 ;
        /*8db0*/                   S2R R24, SR_LTMASK ;
        /*8e80*/                   MOV R15, 0x5 ;
        /*8ef0*/                   STG.E.64 desc[UR8][R6.64+0x20], R32 ;
        /*8f10*/                   STG.E.64 desc[UR8][R6.64+0x28], R16 ;
        /*8f30*/                   MOV R15, 0x4c414553 ;
        /*8f40*/                   STG.E desc[UR8][R6.64+0x38], R5 ;
        /*8f50*/                   MEMBAR.SC.SYS ;
        /*8f60*/                   ERRBAR;
        /*8f70*/                   CGAERRBAR ;
        /*8f90*/                   STG.E.STRONG.SYS desc[UR8][R6.64+0x3c], R15 ;
.L_x_77:
        /*9000*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*90b0*/                   S2R R6, SR_VIRTUALSMID ;
        /*90d0*/                   S2R R20, SR_LANEID ;
        /*9260*/               @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*9280*/                   S2R R26, SR_LTMASK ;
        /*9350*/                   MOV R15, 0x5 ;
        /*9380*/                   MOV R19, 0x4c414553 ;
        /*93d0*/                   STG.E.64 desc[UR8][R16.64+0x20], R32 ;
        /*93e0*/                   STG.E.64 desc[UR8][R16.64+0x28], R4 ;
        /*9400*/                   STG.E desc[UR8][R16.64+0x38], R15 ;
        /*9410*/                   MEMBAR.SC.SYS ;
        /*9420*/                   ERRBAR;
        /*9430*/                   CGAERRBAR ;
        /*9450*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R19 ;
`

	decoderStageMLPSASS = `
        /*9490*/                   CS2R R28, SR_GLOBALTIMERLO ;
        /*94b0*/                   LDS.128 R4, [UR16+0x180] ;
        /*9570*/                   LDG.E.CONSTANT R49, desc[UR8][R30.64] ;
        /*9670*/                   FFMA.FTZ R48, R4, R49, RZ ;
        /*98f0*/                   MUFU.EX2 R37, R37 ;
        /*9960*/                   MUFU.RCP R31, R31 ;
        /*9a00*/                   STS [R30], R41 ;
        /*9a50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*9a80*/                   LDS.128 R4, [UR16+0x80] ;
        /*9b40*/                   LDG.E.CONSTANT R46, desc[UR8][R30.64] ;
        /*9c50*/                   LDS R45, [R45] ;
        /*9c70*/                   FFMA.FTZ R46, R4, R46, R45 ;
        /*9db0*/                   STG.E desc[UR8][R30.64], R33 ;
        /*9df0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*9e20*/                   CS2UR UR4, SR_GLOBALTIMERLO ;
        /*9f00*/                   S2R R4, SR_VIRTUALSMID ;
        /*9f20*/                   S2R R18, SR_LANEID ;
        /*a0b0*/               @P0 ATOMG.E.ADD.64.STRONG.GPU PT, R18, desc[UR8][R18.64+0x20], R20 ;
        /*a0d0*/                   S2R R24, SR_LTMASK ;
        /*a1a0*/                   MOV R15, 0x6 ;
        /*a210*/                   STG.E.64 desc[UR8][R6.64+0x20], R28 ;
        /*a230*/                   STG.E.64 desc[UR8][R6.64+0x28], R16 ;
        /*a250*/                   MOV R15, 0x4c414553 ;
        /*a260*/                   STG.E desc[UR8][R6.64+0x38], R5 ;
        /*a270*/                   MEMBAR.SC.SYS ;
        /*a280*/                   ERRBAR;
        /*a290*/                   CGAERRBAR ;
        /*a2b0*/                   STG.E.STRONG.SYS desc[UR8][R6.64+0x3c], R15 ;
.L_x_87:
        /*a320*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*a3d0*/                   S2R R6, SR_VIRTUALSMID ;
        /*a3f0*/                   S2R R20, SR_LANEID ;
        /*a580*/               @P0 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*a5a0*/                   S2R R26, SR_LTMASK ;
        /*a670*/                   MOV R15, 0x6 ;
        /*a6a0*/                   MOV R19, 0x4c414553 ;
        /*a6f0*/                   STG.E.64 desc[UR8][R16.64+0x20], R28 ;
        /*a700*/                   STG.E.64 desc[UR8][R16.64+0x28], R4 ;
        /*a720*/                   STG.E desc[UR8][R16.64+0x38], R15 ;
        /*a730*/                   MEMBAR.SC.SYS ;
        /*a740*/                   ERRBAR;
        /*a750*/                   CGAERRBAR ;
        /*a770*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R19 ;
`

	decoderMarkerTokenDoneSASS = `
.L_x_86:
        /*a7a0*/                   CS2R R4, SR_GLOBALTIMERLO ;
        /*a850*/                   S2R R6, SR_VIRTUALSMID ;
        /*a870*/                   S2R R20, SR_LANEID ;
        /*aa00*/               @P0 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
        /*aa20*/                   S2R R26, SR_LTMASK ;
        /*aaf0*/                   MOV R15, 0xa ;
        /*ab50*/                   STG.E.64 desc[UR8][R16.64+0x20], R4 ;
        /*ab60*/                   STG.E.64 desc[UR8][R16.64+0x28], R4 ;
        /*ab90*/                   MOV R15, 0x4c414553 ;
        /*aba0*/                   STG.E desc[UR8][R16.64+0x38], R5 ;
        /*abb0*/                   MEMBAR.SC.SYS ;
        /*abc0*/                   ERRBAR;
        /*abd0*/                   CGAERRBAR ;
        /*abf0*/                   STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R15 ;
        /*ac80*/                   EXIT ;
`
)

func instrumentedDecoderLayerCapturedSASS() string {
	return decoderLayerHeaderSASS +
		decoderStageRMSNormSASS +
		decoderStageQKVSASS +
		decoderStageRoPESASS +
		decoderStageAttnSASS +
		decoderStageOProjSASS +
		decoderStageMLPSASS +
		decoderMarkerTokenDoneSASS
}

func TestVerifyInstrumentedDecoderLayerSASS(t *testing.T) {
	cfg := cudalayer.ProjectionNormConfig{
		Dim:     16,
		Threads: 32,
		Epsilon: 1e-5,
	}
	src, entry, err := cudalayer.InstrumentDecoderKernelSource(cfg)
	if err != nil {
		t.Fatalf("InstrumentDecoderKernelSource: %v", err)
	}
	if entry != "InstrumentedDecoderLayer" {
		t.Fatalf("entry = %q, want InstrumentedDecoderLayer", entry)
	}

	// 1. Verify captured real nvdisasm -c (sm_121a) SASS of InstrumentedDecoderLayer.
	fullSASS := instrumentedDecoderLayerCapturedSASS()
	report, err := cudalowering.VerifyGlobalTimerSchedule(fullSASS)
	if err != nil {
		t.Fatalf("VerifyGlobalTimerSchedule(InstrumentedDecoderLayer sm_121a SASS) unexpected error: %v", err)
	}
	if report.TimerReads != 19 {
		t.Fatalf("report.TimerReads = %d, want 19 (6 stages x 3 + 1 token_done marker)", report.TimerReads)
	}
	if report.SyncBarriers != 13 {
		t.Fatalf("report.SyncBarriers = %d, want 13", report.SyncBarriers)
	}
	if report.MemBarriers != 13 {
		t.Fatalf("report.MemBarriers = %d, want 13", report.MemBarriers)
	}
	if report.RingCommits != 13 {
		t.Fatalf("report.RingCommits = %d, want 13", report.RingCommits)
	}
	if len(report.Violations) != 0 {
		t.Fatalf("len(report.Violations) = %d, want 0: %+v", len(report.Violations), report.Violations)
	}

	// 2. Verify per-region attribution + CS2R SR_GLOBALTIMER schedule check against
	// a real cudalayer.TraceDecoderLayer trace (falling back to a matching synthetic
	// decoder trace when a host C++ compiler is unavailable).
	const tokens = 2
	trace, _, err := cudalayer.TraceDecoderLayer(context.Background(), cfg, tokens)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		trace = fallbackDecoderIKETTrace(tokens)
	} else if err != nil {
		t.Fatalf("TraceDecoderLayer: %v", err)
	}

	regionSASS := map[string]string{
		cudalayer.RegionRMSNorm: decoderStageRMSNormSASS,
		cudalayer.RegionQKV:     decoderStageQKVSASS,
		cudalayer.RegionRoPE:    decoderStageRoPESASS,
		cudalayer.RegionAttn:    decoderStageAttnSASS,
		cudalayer.RegionOProj:   decoderStageOProjSASS,
		cudalayer.RegionMLP:     decoderStageMLPSASS,
	}
	attrs, err := cudalowering.AttributeRegionSASS(trace, regionSASS)
	if err != nil {
		t.Fatalf("AttributeRegionSASS(InstrumentedDecoderLayer regions) unexpected error: %v", err)
	}
	if len(attrs) != 6 {
		t.Fatalf("len(attrs) = %d, want 6", len(attrs))
	}

	// 3. Mutation checks on the real InstrumentedDecoderLayer SASS:
	// Mutation A: hoist Stage 2 (qkv) range-end CS2UR SR_GLOBALTIMERLO above BAR.SYNC.
	hoistedQKVStage := strings.Replace(
		decoderStageQKVSASS,
		"        /*2110*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;\n        /*2140*/                   CS2UR UR12, SR_GLOBALTIMERLO ;",
		"        /*2140*/                   CS2UR UR12, SR_GLOBALTIMERLO ;\n        /*2110*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;",
		1,
	)
	if hoistedQKVStage == decoderStageQKVSASS {
		t.Fatal("failed to construct hoisted qkv SASS mutation")
	}
	hoistedFullSASS := strings.Replace(fullSASS, decoderStageQKVSASS, hoistedQKVStage, 1)
	if hoistRep, err := cudalowering.VerifyGlobalTimerSchedule(hoistedFullSASS); err == nil {
		t.Fatalf("VerifyGlobalTimerSchedule(hoisted qkv CS2UR SR_GLOBALTIMERLO above BAR.SYNC) succeeded (%+v), want hoist violation error", hoistRep)
	}
	mutRegionSASS := map[string]string{
		cudalayer.RegionRMSNorm: decoderStageRMSNormSASS,
		cudalayer.RegionQKV:     hoistedQKVStage,
		cudalayer.RegionRoPE:    decoderStageRoPESASS,
		cudalayer.RegionAttn:    decoderStageAttnSASS,
		cudalayer.RegionOProj:   decoderStageOProjSASS,
		cudalayer.RegionMLP:     decoderStageMLPSASS,
	}
	if _, err := cudalowering.AttributeRegionSASS(trace, mutRegionSASS); err == nil {
		t.Fatal("AttributeRegionSASS(hoisted qkv CS2UR SR_GLOBALTIMERLO above BAR.SYNC) succeeded, want hoist violation error")
	}

	// Mutation B: hoist Stage 1 (rmsnorm) range-end CS2UR SR_GLOBALTIMERLO above only the
	// third BAR.SYNC.DEFER_BLOCKING 0x0 (/*0f20*/), leaving two earlier BAR.SYNCs above it.
	hoistedRMSNormThirdBar := strings.Replace(
		fullSASS,
		"        /*0f20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;\n        /*0f50*/                   CS2UR UR12, SR_GLOBALTIMERLO ;",
		"        /*0f50*/                   CS2UR UR12, SR_GLOBALTIMERLO ;\n        /*0f20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;",
		1,
	)
	if _, err := cudalowering.VerifyGlobalTimerSchedule(hoistedRMSNormThirdBar); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(rmsnorm end timer hoisted above final BAR.SYNC) succeeded, want hoist violation error")
	}

	// Mutation C: sink Stage 1 (rmsnorm) range-start CS2R SR_GLOBALTIMERLO below the first BAR.SYNC.
	sunkStartSASS := strings.Replace(
		decoderStageRMSNormSASS,
		"        /*0520*/                   CS2R R6, SR_GLOBALTIMERLO ;\n",
		"",
		1,
	)
	sunkStartSASS = strings.Replace(
		sunkStartSASS,
		"        /*08b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;",
		"        /*08b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;\n        /*0520*/                   CS2R R6, SR_GLOBALTIMERLO ;",
		1,
	)
	if _, err := cudalowering.VerifyGlobalTimerSchedule(sunkStartSASS); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(sunk start CS2R SR_GLOBALTIMERLO below BAR.SYNC) succeeded, want violation error")
	}

	// Mutation D: sink CS2R SR_GLOBALTIMERLO past MEMBAR.SC.SYS before the seal STG.
	sunkPastMembar := strings.Replace(
		decoderStageRMSNormSASS,
		"        /*1440*/                   CS2R R4, SR_GLOBALTIMERLO ;\n",
		"",
		1,
	)
	sunkPastMembar = strings.Replace(
		sunkPastMembar,
		"        /*1850*/                   MEMBAR.SC.SYS ;",
		"        /*1850*/                   MEMBAR.SC.SYS ;\n        /*1440*/                   CS2R R4, SR_GLOBALTIMERLO ;",
		1,
	)
	if _, err := cudalowering.VerifyGlobalTimerSchedule(sunkPastMembar); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(timer sunk past MEMBAR.SC.SYS before seal STG) succeeded, want violation error")
	}

	// Mutation E: strip all SR_GLOBALTIMERLO instructions (fail closed when no timer reads exist).
	noTimersSASS := strings.ReplaceAll(fullSASS, "SR_GLOBALTIMERLO", "SR_TID.X")
	if _, err := cudalowering.VerifyGlobalTimerSchedule(noTimersSASS); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(no SR_GLOBALTIMER reads) succeeded, want error")
	}

	// Mutation F: append ptxas sm_121a/sm_89 out-of-line post-seal __syncwarp(mask)
	// slow-path stubs (WARPSYNC.COLLECTIVE R17 / R25 on sm_121a and WARPSYNC R20 on sm_89)
	// after EXIT; valid post-seal reconvergence must pass, while hoisting the end timer
	// above a pre-commit WARPSYNC.COLLECTIVE R17 must fail.
	postSealWarpSyncSASS := fullSASS + `
        /*ac80*/                   WARPSYNC.COLLECTIVE R17 ;
        /*b460*/                   WARPSYNC.COLLECTIVE R25, (.L_x_198) ;
        /*b480*/                   WARPSYNC R20 ;
`
	if _, err := cudalowering.VerifyGlobalTimerSchedule(postSealWarpSyncSASS); err != nil {
		t.Fatalf("VerifyGlobalTimerSchedule(post-seal WARPSYNC.COLLECTIVE R17/R25) unexpected error: %v", err)
	}
	preCommitWarpSyncMutant := strings.Replace(
		decoderStageRMSNormSASS,
		"        /*0f20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;\n        /*0f50*/                   CS2UR UR12, SR_GLOBALTIMERLO ;",
		"        /*0f50*/                   CS2UR UR12, SR_GLOBALTIMERLO ;\n        /*0f20*/                   WARPSYNC.COLLECTIVE R17 ;",
		1,
	)
	if preCommitWarpSyncMutant == decoderStageRMSNormSASS {
		t.Fatal("failed to construct pre-commit WARPSYNC.COLLECTIVE R17 mutant")
	}
	if _, err := cudalowering.VerifyGlobalTimerSchedule(preCommitWarpSyncMutant); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(timer hoisted above pre-commit WARPSYNC.COLLECTIVE R17) succeeded, want hoist violation error")
	}
	postSealAllLanesWarpSyncMutant := fullSASS + "\n        /*b500*/                   WARPSYNC 0xffffffff ;\n"
	if _, err := cudalowering.VerifyGlobalTimerSchedule(postSealAllLanesWarpSyncMutant); err == nil {
		t.Fatal("VerifyGlobalTimerSchedule(trailing all-lanes WARPSYNC 0xffffffff without timer) succeeded, want hoist violation error")
	}

	// 4. Live toolchain verification: when nvcc and nvdisasm are in PATH, compile
	// the actual cudalayer.InstrumentDecoderKernelSource CUDA C++ source with
	// cudaprofile.cuh to a cubin and disassemble with nvdisasm -c.
	nvccPath, nvccErr := exec.LookPath("nvcc")
	nvdisasmPath, nvdisasmErr := exec.LookPath("nvdisasm")
	if nvccErr == nil && nvdisasmErr == nil {
		liveSASS := compileAndDisassembleDecoderSASS(t, nvccPath, nvdisasmPath, src)
		liveRep, err := cudalowering.VerifyGlobalTimerSchedule(liveSASS)
		if err != nil {
			t.Fatalf("VerifyGlobalTimerSchedule(live nvcc+nvdisasm InstrumentedDecoderLayer SASS) error: %v", err)
		}
		if liveRep.TimerReads < 7 || liveRep.SyncBarriers < 6 {
			t.Fatalf("live SASS report = %+v, want TimerReads>=7 and SyncBarriers>=6", liveRep)
		}
		mutLiveSASS, ok := hoistFirstPostBarrierTimerInSASS(liveSASS)
		if !ok {
			t.Fatal("failed to locate BAR.SYNC -> CS2R/CS2UR SR_GLOBALTIMER pair in live nvdisasm output")
		}
		if _, err := cudalowering.VerifyGlobalTimerSchedule(mutLiveSASS); err == nil {
			t.Fatal("VerifyGlobalTimerSchedule(mutated live nvdisasm SASS) succeeded, want hoist violation error")
		}
	}
}

func compileAndDisassembleDecoderSASS(t *testing.T, nvccPath, nvdisasmPath, src string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		t.Fatalf("write cudaprofile.cuh: %v", err)
	}
	cuPath := filepath.Join(dir, "decoder.cu")
	if err := os.WriteFile(cuPath, []byte(src), 0o644); err != nil {
		t.Fatalf("write decoder.cu: %v", err)
	}
	cubinPath := filepath.Join(dir, "decoder.cubin")

	var lastOut []byte
	var compErr error
	for _, arch := range []string{"sm_121a", "sm_100a", "sm_90a", "sm_89", "sm_80"} {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		cmd := exec.CommandContext(ctx, nvccPath, "-std=c++17", "--use_fast_math", "-arch="+arch, "-I", dir, "-cubin", cuPath, "-o", cubinPath)
		out, err := cmd.CombinedOutput()
		cancel()
		if err == nil {
			compErr = nil
			break
		}
		lastOut = out
		compErr = err
	}
	if compErr != nil {
		t.Fatalf("nvcc -cubin decoder.cu: %v\n%s", compErr, lastOut)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	sassOut, err := exec.CommandContext(ctx, nvdisasmPath, "-c", cubinPath).CombinedOutput()
	if err != nil {
		t.Fatalf("nvdisasm -c decoder.cubin: %v\n%s", err, sassOut)
	}
	return string(sassOut)
}

func hoistFirstPostBarrierTimerInSASS(sass string) (string, bool) {
	lines := strings.Split(sass, "\n")
	barIdx := -1
	for i, line := range lines {
		up := strings.ToUpper(line)
		if strings.Contains(up, "BAR.SYNC") {
			barIdx = i
			continue
		}
		if barIdx >= 0 && strings.Contains(up, "SR_GLOBALTIMER") {
			timerLine := lines[i]
			copy(lines[barIdx+1:i+1], lines[barIdx:i])
			lines[barIdx] = timerLine
			return strings.Join(lines, "\n"), true
		}
	}
	return "", false
}

func fallbackDecoderIKETTrace(tokens int) *iket.Trace {
	regions := cudalayer.DecoderIKETRegions()
	names := append(append([]string(nil), regions...), cudalayer.MarkerTokenDone)
	var ranges []iket.Range
	var markers []iket.Marker
	ts := uint64(1000)
	for tok := 0; tok < tokens; tok++ {
		for rIdx := range regions {
			ranges = append(ranges, iket.Range{
				WarpLocIdxs:  []int{0},
				StartTs:      ts,
				EndTs:        ts + 500,
				RangeNameIdx: rIdx,
				PayloadType:  iket.PayloadUI32,
				PayloadVal:   iket.Uint64Payload(uint64(tok)),
			})
			ts += 600
		}
		markers = append(markers, iket.Marker{
			LocIdx:        0,
			Timestamp:     ts,
			MarkerNameIdx: len(regions),
			PayloadType:   iket.PayloadUI32,
			PayloadVal:    iket.Uint64Payload(uint64(tok)),
		})
		ts += 100
	}
	return &iket.Trace{
		StringTable: names,
		LocationTable: []iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "InstrumentedDecoderLayer",
				GridDimX:   1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
				Ranges:  ranges,
				Markers: markers,
			},
		},
	}
}

func ExampleVerifyGlobalTimerSchedule() {
	sass := `
		/*0520*/ CS2R R6, SR_GLOBALTIMERLO ;
		/*0890*/ STS [R14], R37 ;
		/*0f20*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
		/*0f50*/ CS2UR UR12, SR_GLOBALTIMERLO ;
		/*11d0*/ @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;
		/*1390*/ MEMBAR.SC.SYS ;
		/*13d0*/ STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R21 ;
	`
	rep, err := cudalowering.VerifyGlobalTimerSchedule(sass)
	fmt.Printf("timers=%d sync_bars=%d mem_bars=%d commits=%d violations=%d err=%v\n",
		rep.TimerReads, rep.SyncBarriers, rep.MemBarriers, rep.RingCommits, len(rep.Violations), err)
	// Output:
	// timers=2 sync_bars=1 mem_bars=1 commits=1 violations=0 err=<nil>
}
