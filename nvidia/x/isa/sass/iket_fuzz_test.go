package sass_test

import (
	"testing"

	isasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func seedSASSIKETTrace() *ikettrace.Trace {
	return &ikettrace.Trace{
		StringTable: []string{"gemm_mainloop", "spill_epilogue"},
		LocationTable: []ikettrace.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []ikettrace.Launch{
			{
				KernelName: "sm100_gemm",
				GridDimX:   1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges: []ikettrace.Range{
					{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 1800, RangeNameIdx: 0},
					{WarpLocIdxs: []int{0}, StartTs: 1800, EndTs: 2600, RangeNameIdx: 0},
					{WarpLocIdxs: []int{0}, StartTs: 2600, EndTs: 3500, RangeNameIdx: 1},
				},
			},
		},
	}
}

func FuzzAttributeRegionSASS(f *testing.F) {
	f.Add(
		"/*0000*/ LDSM.16.M88.4 R4, [R8];\n/*0010*/ HMMA.16816.F32 R16, R4, R12, R16;\n/*0020*/ UTMMA.16816 [UR0], R4, R8;",
		"/*0100*/ STL.E.64 [R1+0x20], R16;\n/*0110*/ @P0 LDL.E.64 R16, [R1+0x20];\n/*0120*/ STG.E.128 [R2.64], R16;",
	)
	f.Add(
		"/*0040*/ DEPBAR.LE SB0, 0x0;\n/*0050*/ BAR.SYNC 0x0;\n/*0060*/ BSYNC B0;\n/*0070*/ WARPSYNC 0xffffffff;",
		"/*0080*/ UTMALDG.2D [UR4], [R2];\n/*0090*/ LDGSTS.E.BYPASS.128 [R8], [R4.64];\n/*00a0*/ STS.128 [R10], R12;",
	)
	f.Add("", "")
	f.Add("/* unterminated comment", "// only comment\n.L_label:\n@P0 ;")

	trace := seedSASSIKETTrace()

	f.Fuzz(func(t *testing.T, mainloopSASS, epilogueSASS string) {
		regionSASS := map[string]string{
			"gemm_mainloop":  mainloopSASS,
			"spill_epilogue": epilogueSASS,
		}
		attrs, err := isasass.AttributeRegionSASS(trace, regionSASS)
		if err != nil {
			return
		}
		if len(attrs) == 0 {
			t.Fatal("AttributeRegionSASS returned empty slice with nil error")
		}
		for _, a := range attrs {
			if a.TotalInsts <= 0 {
				t.Fatalf("region %q has TotalInsts=%d", a.Region, a.TotalInsts)
			}
			if a.BoundClass == "" {
				t.Fatalf("region %q has empty BoundClass", a.Region)
			}
		}
	})
}

func FuzzVerifyGlobalTimerSchedule(f *testing.F) {
	f.Add("/*0520*/ CS2R R6, SR_GLOBALTIMERLO ;\n/*0f20*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;\n/*0f50*/ CS2UR UR12, SR_GLOBALTIMERLO ;\n/*11d0*/ @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R20, desc[UR8][R20.64+0x20], R22 ;\n/*1390*/ MEMBAR.SC.SYS ;\n/*13d0*/ STG.E.STRONG.SYS desc[UR8][R16.64+0x3c], R21 ;")
	f.Add("/*2140*/ CS2UR UR12, SR_GLOBALTIMERLO ;\n/*2110*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;\n/*23c0*/ @P3 ATOMG.E.ADD.64.STRONG.GPU PT, R18, desc[UR8][R18.64+0x20], R20 ;")
	f.Add("/*08b0*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;\n/*0520*/ CS2R R6, SR_GLOBALTIMERLO ;")
	f.Add("/*1850*/ MEMBAR.SC.SYS ;\n/*1440*/ CS2R R4, SR_GLOBALTIMERLO ;\n/*1890*/ STG.E.STRONG.SYS desc[UR8][R18.64+0x3c], R21 ;")
	f.Add("")

	f.Fuzz(func(t *testing.T, sass string) {
		rep, err := isasass.VerifyGlobalTimerSchedule(sass)
		if err == nil {
			if rep.TimerReads <= 0 {
				t.Fatalf("VerifyGlobalTimerSchedule returned nil error with TimerReads=%d", rep.TimerReads)
			}
			if len(rep.Violations) != 0 {
				t.Fatalf("VerifyGlobalTimerSchedule returned nil error with Violations=%+v", rep.Violations)
			}
		}
	})
}

func BenchmarkAttributeRegionSASS(b *testing.B) {
	trace := seedSASSIKETTrace()
	regionSASS := map[string]string{
		"gemm_mainloop": `
			/*0000*/ LDSM.16.M88.4 R4, [R8];
			/*0010*/ HMMA.16816.F32 R16, R4, R12, R16;
			/*0020*/ HMMA.16816.F32 R20, R4, R14, R20;
			/*0030*/ UTMMA.16816 [UR0], R4, R8;
		`,
		"spill_epilogue": `
			/*0100*/ STL.E.64 [R1+0x20], R16;
			/*0110*/ LDL.E.64 R16, [R1+0x20];
			/*0120*/ STG.E.128 [R2.64], R16;
		`,
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := isasass.AttributeRegionSASS(trace, regionSASS); err != nil {
			b.Fatal(err)
		}
	}
}
