package advise

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Hand-written sm_121a fixtures: the smallest listings that carry each
// pattern, not compiler output.

const laneTIDFixture = `
code for sm_121a
Function : k
/*0000*/ S2R R3, SR_TID.X ;
/*0010*/ NOP ;
/*0020*/ LOP3.LUT P0, RZ, R3, 0x1f, RZ, 0xc0, !PT ;
/*0030*/ NOP ;
/*0040*/ @P0 EXIT ;
/*0050*/ R2UR UR4, R5 ;
/*0060*/ EXIT ;
`

const convergenceFixture = `
code for sm_121a
Function : k
/*0000*/ WARPSYNC.ALL ;
/*0010*/ LDSM.16.M88.4 R4, [R2] ;
/*0020*/ BSSY.RECONVERGENT B0, 0x60 ;
/*0030*/ SHFL.IDX PT, R5, R4, RZ, 0x1f ;
/*0040*/ BSYNC.RECONVERGENT B0 ;
/*0060*/ EXIT ;
`

const storeFixture = `
code for sm_121a
Function : k
/*0000*/ STG.E desc[UR4][R2.64], R5 ;
/*0010*/ STG.E.128 desc[UR4][R2.64+0x10], R8 ;
/*0020*/ EXIT ;
`

const kLoopFixture = `
code for sm_121a
Function : k
/*0000*/ MOV R0, RZ ;
/*0010*/ OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R12, R8, R4, R12, R2, R3, URZ ;
/*0020*/ NOP ;
/*0030*/ OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R16, R8, R6, R16, R2, R3, URZ ;
/*0040*/ IADD R0, R0, 0x1 ;
/*0050*/ ISETP.NE.AND P0, PT, R0, R1, PT ;
/*0060*/ @P0 BRA 0x10 ;
/*0070*/ EXIT ;
`

const ringFixture = `
code for sm_121a
Function : k
/*0000*/ SYNCS.EXCH.64 URZ, [UR4], UR6 ;
/*0010*/ SYNCS.EXCH.64 URZ, [UR4+0x8], UR8 ;
/*0020*/ SYNCS.EXCH.64 URZ, [UR4+0x10], UR6 ;
/*0030*/ SYNCS.EXCH.64 URZ, [UR4+0x18], UR8 ;
/*0040*/ MOV R3, 0x4800 ;
/*0050*/ SYNCS.ARRIVE.TRANS64 RZ, [R2+URZ], R3 ;
/*0060*/ NOP ;
/*0070*/ EXIT ;
`

func parseFixture(t *testing.T, text string) *sass.Function {
	t.Helper()
	d, err := sass.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Functions) != 1 {
		t.Fatalf("got %d functions, want 1", len(d.Functions))
	}
	return d.Functions[0]
}

func TestLaneFromTID(t *testing.T) {
	for _, tt := range []struct {
		name, text string
		want       int
	}{
		{"tid lane test", laneTIDFixture, 1},
		{"laneid", strings.ReplaceAll(laneTIDFixture, "SR_TID.X", "SR_LANEID"), 0},
		{"tid.y", strings.ReplaceAll(laneTIDFixture, "SR_TID.X", "SR_TID.Y"), 0},
		{"other mask", strings.ReplaceAll(laneTIDFixture, "0x1f, RZ", "0x3f, RZ"), 0},
		{"value not predicate", strings.ReplaceAll(laneTIDFixture, "LOP3.LUT P0, RZ, R3", "LOP3.LUT R7, RZ, R3"), 0},
		{"unguarded", strings.ReplaceAll(laneTIDFixture, "@P0 EXIT", "NOP"), 0},
		{"tid overwritten", strings.Replace(laneTIDFixture, "NOP", "MOV R3, RZ", 1), 0},
		{"predicate redefined", strings.ReplaceAll(laneTIDFixture, "/*0030*/ NOP", "/*0030*/ ISETP.NE.AND P0, PT, R1, RZ, PT"), 0},
		{"branch guard", strings.ReplaceAll(laneTIDFixture, "@P0 EXIT", "@!P0 BRA 0x60"), 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := len(laneFromTID(parseFixture(t, tt.text))); got != tt.want {
				t.Fatalf("got %d, want %d", got, tt.want)
			}
		})
	}
}

func TestConvergenceGuards(t *testing.T) {
	for _, tt := range []struct {
		name, text string
		want       int
	}{
		{"warpsync and bssy", convergenceFixture, 2},
		{"no warpsync", strings.ReplaceAll(convergenceFixture, "WARPSYNC.ALL", "NOP"), 1},
		{"bssy without collective", strings.ReplaceAll(convergenceFixture, "SHFL.IDX PT, R5, R4, RZ, 0x1f", "IADD R5, R4, 0x1"), 1},
		{"masked warpsync", strings.ReplaceAll(convergenceFixture, "WARPSYNC.ALL", "WARPSYNC 0xffff"), 1},
		{"none", strings.NewReplacer("WARPSYNC.ALL", "NOP", "SHFL.IDX PT, R5, R4, RZ, 0x1f", "NOP").Replace(convergenceFixture), 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := len(convergenceGuards(parseFixture(t, tt.text))); got != tt.want {
				t.Fatalf("got %d, want %d", got, tt.want)
			}
		})
	}
}

func TestStoreWidthAndPolicy(t *testing.T) {
	for _, tt := range []struct {
		op     string
		bits   int
		policy bool
	}{
		{"STG.E", 32, false},
		{"STG.E.U8", 8, false},
		{"STG.E.64", 64, false},
		{"STG.E.128", 128, false},
		{"STG.E.NA.128", 128, true},
		{"STG.E.ENL2.256", 256, false},
		{"STG.E.NA.EFL2.256", 256, true},
	} {
		if got := storeBits(tt.op); got != tt.bits {
			t.Errorf("storeBits(%s) = %d, want %d", tt.op, got, tt.bits)
		}
		if got := storePolicy(tt.op); got != tt.policy {
			t.Errorf("storePolicy(%s) = %v, want %v", tt.op, got, tt.policy)
		}
	}
}

func TestUntailedMMALoop(t *testing.T) {
	for _, tt := range []struct {
		name, text string
		want       bool
	}{
		{"one block in loop", kLoopFixture, true},
		{"tail branch splits mmas", strings.ReplaceAll(kLoopFixture, "/*0020*/ NOP", "/*0020*/ @!P1 BRA 0x40"), false},
		{"no loop", strings.ReplaceAll(kLoopFixture, "@P0 BRA 0x10", "NOP"), false},
		{"single mma", strings.ReplaceAll(kLoopFixture, "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R16, R8, R6, R16, R2, R3, URZ", "NOP"), false},
		{"forward branch only", strings.ReplaceAll(kLoopFixture, "@P0 BRA 0x10", "@P0 BRA 0x70"), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, got := untailedMMALoop(parseFixture(t, tt.text)); got != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

func TestMbarrierRing(t *testing.T) {
	for _, tt := range []struct {
		name, text   string
		ok           bool
		stages, size int
	}{
		{"two stages", ringFixture, true, 2, 0x4800},
		{"immediate count", strings.ReplaceAll(ringFixture, "[R2+URZ], R3", "[R2+URZ], 0x2000"), true, 2, 0x2000},
		{"unknown count", strings.ReplaceAll(ringFixture, "MOV R3, 0x4800", "LDS R3, [R4]"), false, 0, 0},
		{"odd inits", strings.ReplaceAll(ringFixture, "/*0030*/ SYNCS.EXCH.64 URZ, [UR4+0x18], UR8", "/*0030*/ NOP"), false, 0, 0},
		{"two sizes", strings.ReplaceAll(ringFixture, "/*0060*/ NOP", "/*0060*/ SYNCS.ARRIVE.TRANS64 RZ, [R2+URZ], 0x100"), false, 0, 0},
		{"plain arrive", strings.ReplaceAll(ringFixture, "SYNCS.ARRIVE.TRANS64 RZ", "SYNCS.ARRIVE.TRANS64.A1T0 RZ"), false, 0, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, ok := mbarrierRing(parseFixture(t, tt.text))
			if ok != tt.ok || r.barriers/2 != tt.stages || r.stageBytes != tt.size {
				t.Fatalf("got %+v %v, want %d stages of %d, %v", r, ok, tt.stages, tt.size, tt.ok)
			}
		})
	}
}

func sm121Rules(t *testing.T, text string, resources []kernelResource) map[string]int {
	t.Helper()
	d, err := sass.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	r := &Report{}
	sm121Codegen(r, d, nil, resources)
	got := make(map[string]int)
	for _, item := range r.Items {
		if item.EvidenceLevel != EvidenceSuspected || item.Severity != SeverityContext || !item.NoRuntimeAttribution {
			t.Fatalf("static pattern promoted to a runtime claim: %+v", item)
		}
		got[item.Rule]++
	}
	return got
}

func TestSM121CodegenAudit(t *testing.T) {
	noNTID := []kernelResource{{KernelResourceInfo: sass.KernelResourceInfo{Name: "k"}}}
	withNTID := []kernelResource{{KernelResourceInfo: sass.KernelResourceInfo{Name: "k", ReqNTID: [3]int{288, 1, 1}}}}
	for _, tt := range []struct {
		name, text string
		resources  []kernelResource
		rule       string
		want       int
	}{
		{"lane", laneTIDFixture, nil, "lane-from-tid", 1},
		{"lane without r2ur", strings.ReplaceAll(laneTIDFixture, "R2UR UR4, R5", "NOP"), nil, "lane-from-tid", 0},
		{"reqntid missing", convergenceFixture, noNTID, "reqntid-convergence", 1},
		{"reqntid present", convergenceFixture, withNTID, "reqntid-convergence", 0},
		{"reqntid unread", convergenceFixture, nil, "reqntid-convergence", 0},
		{"narrow stores", storeFixture, nil, "store-width", 1},
		{"v8 store", strings.ReplaceAll(storeFixture, "STG.E.128", "STG.E.ENL2.256"), nil, "store-width", 0},
		{"no policy", storeFixture, nil, "store-policy", 1},
		{"policy", strings.ReplaceAll(storeFixture, "STG.E.128", "STG.E.NA.EFL2.256"), nil, "store-policy", 0},
		{"k tail", kLoopFixture, nil, "mma-k-tail", 1},
		{"ring room", ringFixture, nil, "ring-depth", 1},
		{"ring full", strings.ReplaceAll(ringFixture, "0x4800", "0x8400"), nil, "ring-depth", 0},
		{"other target", strings.ReplaceAll(laneTIDFixture, "sm_121a", "sm_120a"), nil, "lane-from-tid", 0},
		{"no target", strings.ReplaceAll(kLoopFixture, "code for sm_121a", ""), nil, "mma-k-tail", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := sm121Rules(t, tt.text, tt.resources)[tt.rule]; got != tt.want {
				t.Fatalf("%s: got %d findings, want %d", tt.rule, got, tt.want)
			}
		})
	}
}

func TestSM121OptinBudget(t *testing.T) {
	dev, err := sass.LookupDevice("sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	// 2 stages of 0x4800 leave room for a third; 2 of 0x8400 do not.
	if got := dev.MaxSharedMemoryOptin; got != 101376 {
		t.Fatalf("sm_121a opt-in = %d, want 101376 (cudaDevAttrMaxSharedMemoryPerBlockOptin on GB10)", got)
	}
}

// TestNVFP4Ladder checks the hints against the GB10 NVFP4 GEMM ladder's
// rung cubins: each hint fires on the rung before the change that removes
// it and is gone on the rung after. The cubins and listings are compiler
// output of kernels kept outside this repository; set NVFP4_LADDER to
// their directory (rN.cubin and rN.sass, cuobjdump -sass) to run it.
func TestNVFP4Ladder(t *testing.T) {
	dir := os.Getenv("NVFP4_LADDER")
	if dir == "" {
		t.Skip("NVFP4_LADDER not set")
	}
	rules := func(rung string) map[string]int {
		text, err := os.ReadFile(filepath.Join(dir, rung+".sass"))
		if err != nil {
			t.Fatal(err)
		}
		cubin, err := os.ReadFile(filepath.Join(dir, rung+".cubin"))
		if err != nil {
			t.Fatal(err)
		}
		infos, err := sass.ReadKernelInfoBytes(cubin)
		if err != nil {
			t.Fatal(err)
		}
		var res []kernelResource
		for _, k := range infos {
			res = append(res, kernelResource{KernelResourceInfo: k})
		}
		return sm121Rules(t, string(text), res)
	}
	for _, tt := range []struct {
		rule, before, after string
	}{
		{"lane-from-tid", "r0", "r1"},
		{"ring-depth", "r1", "r2"},
		{"store-width", "r2", "r3"},
		{"store-policy", "r3", "r4"},
		{"reqntid-convergence", "r4", "r5"},
		{"mma-k-tail", "r5", "r6"},
	} {
		t.Run(tt.rule, func(t *testing.T) {
			before, after := rules(tt.before), rules(tt.after)
			if before[tt.rule] == 0 {
				t.Errorf("%s: no %s finding; want one", tt.before, tt.rule)
			}
			if after[tt.rule] != 0 {
				t.Errorf("%s: %d %s findings; want none", tt.after, after[tt.rule], tt.rule)
			}
			t.Logf("%s %v; %s %v", tt.before, before, tt.after, after)
		})
	}
}

func TestSM121CodegenAnalyze(t *testing.T) {
	for _, tt := range []struct {
		name, text, rule string
		want             int
	}{
		{"store width", storeFixture, "store-width", 1},
		{"store policy", storeFixture, "store-policy", 1},
		{"other target", strings.ReplaceAll(storeFixture, "sm_121a", "sm_90a"), "store-width", 0},
		// No cubin in the capture: REQNTID is unread, so no finding.
		{"reqntid unread", convergenceFixture, "reqntid-convergence", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			report, err := Analyze(electedBulkEnvelope(t, tt.text))
			if err != nil {
				t.Fatal(err)
			}
			got := 0
			for _, item := range report.Items {
				if item.Rule == tt.rule {
					got++
					assertNoRuntimeAttribution(t, item)
				}
			}
			if got != tt.want {
				t.Fatalf("got %d %s findings, want %d", got, tt.rule, tt.want)
			}
		})
	}
}
