package advise

import (
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	isa_sass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAdvice_UncoalescedMemoryAccess(t *testing.T) {
	const sampleLDGSASS = `
	.section	.text.uncoalesced_load,"ax",@progbits
uncoalesced_load:
.text.uncoalesced_load:
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/                   LDG.E.128 R0, [R2] ;
        /*0020*/                   EXIT ;
`

	tests := []struct {
		name         string
		cap          *obsprofcore.Capture
		wantWarning  bool
		wantCategory Category
		wantSeverity Severity
		wantFinding  string
		wantRec      string
	}{
		{
			name: "uncoalesced_ldg_mem_throttle_gt_35pct",
			cap: &obsprofcore.Capture{
				Code: obsprofcore.CodeFiles{SASS: "kernels.sass"},
				Files: map[string][]byte{
					"kernels.sass": []byte(sampleLDGSASS),
				},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{
						{Type: "stall_scoreboard", Unit: "count"},
						{Type: "stall_mem", Unit: "count"},
					},
					Function: []*profile.Function{
						{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"},
					},
					Location: []*profile.Location{
						{ID: 1, Address: 0x0010, Line: []profile.Line{{Function: &profile.Function{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"}, Line: 42}}},
					},
					Sample: []*profile.Sample{
						{
							Location: []*profile.Location{
								{ID: 1, Address: 0x0010, Line: []profile.Line{{Function: &profile.Function{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"}, Line: 42}}},
							},
							Value: []int64{550, 450}, // 450 / 1000 = 45% > 35%
							Label: map[string][]string{
								"kernel": {"uncoalesced_load"},
							},
						},
					},
				},
			},
			wantWarning:  true,
			wantCategory: CategoryMemory,
			wantSeverity: SeverityCost,
			wantFinding:  "Memory stalls dominate this load: stall_mem is 45.0% of stalls",
			wantRec:      "Check whether adjacent lane IDs access contiguous bytes",
		},
		{
			name: "uncoalesced_critical_high_mem_stalls_60pct",
			cap: &obsprofcore.Capture{
				Code: obsprofcore.CodeFiles{SASS: "kernels.sass"},
				Files: map[string][]byte{
					"kernels.sass": []byte(sampleLDGSASS),
				},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{
						{Type: "stall_math", Unit: "count"},
						{Type: "stall_mem", Unit: "count"},
					},
					Function: []*profile.Function{
						{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"},
					},
					Location: []*profile.Location{
						{ID: 1, Address: 0x0010, Line: []profile.Line{{Function: &profile.Function{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"}, Line: 42}}},
					},
					Sample: []*profile.Sample{
						{
							Location: []*profile.Location{
								{ID: 1, Address: 0x0010, Line: []profile.Line{{Function: &profile.Function{ID: 1, Name: "uncoalesced_load", Filename: "uncoalesced.cu"}, Line: 42}}},
							},
							Value: []int64{400, 600}, // 600 / 1000 = 60% >= 50% -> Critical
							Label: map[string][]string{
								"kernel": {"uncoalesced_load"},
							},
						},
					},
				},
			},
			wantWarning:  true,
			wantCategory: CategoryMemory,
			wantSeverity: SeverityCost,
			wantFinding:  "Memory stalls dominate this load: stall_mem is 60.0% of stalls",
			wantRec:      "Check whether adjacent lane IDs access contiguous bytes",
		},
		{
			name: "coalesced_ldg_low_mem_stalls_15pct",
			cap: &obsprofcore.Capture{
				Code: obsprofcore.CodeFiles{SASS: "kernels.sass"},
				Files: map[string][]byte{
					"kernels.sass": []byte(sampleLDGSASS),
				},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{
						{Type: "stall_scoreboard", Unit: "count"},
						{Type: "stall_mem", Unit: "count"},
					},
					Location: []*profile.Location{
						{ID: 1, Address: 0x0010},
					},
					Sample: []*profile.Sample{
						{
							Location: []*profile.Location{{ID: 1, Address: 0x0010}},
							Value:    []int64{85, 15}, // 15% <= 35%
							Label: map[string][]string{
								"kernel": {"uncoalesced_load"},
							},
						},
					},
				},
			},
			wantWarning: false,
		},
		{
			name: "address_arithmetic_non_contiguous_stride_label",
			cap: &obsprofcore.Capture{
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "samples", Unit: "count"}},
					Sample: []*profile.Sample{
						{
							Value: []int64{100},
							Label: map[string][]string{
								"kernel": {"strided_access_kernel"},
								"stride": {"32"},
							},
						},
					},
				},
			},
			wantWarning:  true,
			wantCategory: CategoryMemory,
			wantSeverity: SeverityCost,
			wantFinding:  "Threads within the warp generate strided or disparate 128-byte cache line requests",
			wantRec:      "Align and coalesce thread access so adjacent lane IDs access contiguous bytes within a single 128B cache line",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			report, err := Analyze(tt.cap)
			if err != nil {
				t.Fatalf("Analyze failed: %v", err)
			}

			var found bool
			for _, item := range findings(report) {
				if item.Category == tt.wantCategory && (tt.wantSeverity == "" || item.Severity == tt.wantSeverity) &&
					strings.Contains(item.Finding, tt.wantFinding) {
					found = true
					if !strings.Contains(item.ActionableRecommendation, tt.wantRec) {
						t.Errorf("recommendation = %q, want containing %q", item.ActionableRecommendation, tt.wantRec)
					}
					break
				}
			}

			if tt.wantWarning && !found {
				t.Errorf("did not find expected uncoalesced memory warning; items: %+v", report.Items)
			} else if !tt.wantWarning && found {
				t.Errorf("unexpected uncoalesced memory warning found in %+v", report.Items)
			}
		})
	}
}

func TestAdvice_ScoreboardAndBranchStalls(t *testing.T) {
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{
				{Type: "stall_scoreboard", Unit: "count"},
				{Type: "stall_branch", Unit: "count"},
				{Type: "stall_math", Unit: "count"},
			},
			Sample: []*profile.Sample{
				{
					Location: []*profile.Location{
						{ID: 1, Address: 0x100, Line: []profile.Line{
							{Function: &profile.Function{ID: 1, Name: "k_stalls"}, Line: 10},
						}},
					},
					Value: []int64{80, 0, 20}, // Scoreboard: 80% >= 25% and 80 >= 50
					Label: map[string][]string{"opcode": {"FADD"}},
				},
				{
					Location: []*profile.Location{
						{ID: 2, Address: 0x200, Line: []profile.Line{
							{Function: &profile.Function{ID: 1, Name: "k_stalls"}, Line: 20},
						}},
					},
					Value: []int64{0, 70, 30}, // Branch: 70% >= 20% and 70 >= 50
					Label: map[string][]string{"opcode": {"BRA"}},
				},
			},
		},
	}

	report, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze failed: %v", err)
	}

	var foundScoreboard, foundBranch bool
	for _, it := range findings(report) {
		if strings.Contains(it.Finding, "Register scoreboard latency stall") {
			foundScoreboard = true
			if !strings.Contains(it.ActionableRecommendation, "software pipelining") {
				t.Errorf("expected software pipelining recommendation, got: %s", it.ActionableRecommendation)
			}
		}
		if strings.Contains(it.Finding, "Warp branch divergence") {
			foundBranch = true
			if !strings.Contains(it.ActionableRecommendation, "branchless predicated selects") {
				t.Errorf("expected branchless recommendation, got: %s", it.ActionableRecommendation)
			}
		}
	}
	if !foundScoreboard {
		t.Errorf("did not find expected register scoreboard finding")
	}
	if !foundBranch {
		t.Errorf("did not find expected warp branch divergence finding")
	}
}

func TestAdvice_StallAttributionAndDefUseDistance(t *testing.T) {
	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"kernel.sass": []byte(`
Function : ds4_q2_k_selected_q8_1_gather
        /*0000*/ LDG.E R1, [R2] ;
        /*0010*/ BRA 0x30 ;
        /*0020*/ FADD R3, R1, R4 ;
        /*0030*/ EXIT ;
`)},
		Code: obsprofcore.CodeFiles{SASS: "kernel.sass"},
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{
				{Type: "stall_scoreboard", Unit: "count"},
				{Type: "stall_branch", Unit: "count"},
				{Type: "stall_math", Unit: "count"},
			},
			Sample: []*profile.Sample{
				{Location: []*profile.Location{{Address: 0x20, Line: []profile.Line{{Function: &profile.Function{Name: "ds4_q2_k_selected_q8_1_gather"}}}}}, Value: []int64{80, 0, 20}},
				{Location: []*profile.Location{{Address: 0x20, Line: []profile.Line{{Function: &profile.Function{Name: "ds4_q2_k_selected_q8_1_gather"}}}}}, Value: []int64{0, 80, 20}},
			},
		},
	}
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	var scoreboard, branch bool
	for _, item := range findings(report) {
		if strings.Contains(item.Finding, "Register scoreboard latency stall") {
			scoreboard = true
			if !strings.Contains(item.Finding, "instructions later") {
				t.Errorf("scoreboard finding lacks measured def-use distance: %s", item.Finding)
			}
		}
		if strings.Contains(item.Finding, "Warp branch divergence") {
			branch = true
			if item.Location.PC != 0x10 || !strings.Contains(item.Finding, "preceding BRA") {
				t.Errorf("branch stall was not attributed to preceding branch: %+v", item)
			}
		}
	}
	if !scoreboard || !branch {
		t.Fatalf("missing scoreboard=%v branch=%v findings: %+v", scoreboard, branch, report.Items)
	}
}

// TestNearestLoadUseDistinctKernelsAndAddressSpaceGuard is the B4 control:
// two kernels with deliberately different def-use distances must report
// different distances, a stall on a second load must not be attributed to an
// earlier unrelated load, and an out-of-range (image-absolute) PC must return
// zero rather than fabricating a def-use pair.
func TestNearestLoadUseDistinctKernelsAndAddressSpaceGuard(t *testing.T) {
	shortFn := &isa_sass.Function{
		Name: "short_k",
		Instructions: []isa_sass.Instruction{
			{Address: 0x00, Opcode: "LDG.E", Operands: "R0, [R2]"},
			{Address: 0x10, Opcode: "NOP"},
			{Address: 0x20, Opcode: "FADD", Operands: "R1, R0, R3"},
		},
	}
	longFn := &isa_sass.Function{
		Name: "long_k",
		Instructions: []isa_sass.Instruction{
			{Address: 0x00, Opcode: "LDG.E", Operands: "R0, [R2]"},
			{Address: 0x10, Opcode: "IADD3", Operands: "R1, R0, 0x1, RZ"},
			{Address: 0x20, Opcode: "LDG.E", Operands: "R4, [R6]"},
			{Address: 0x30, Opcode: "NOP"},
			{Address: 0x40, Opcode: "NOP"},
			{Address: 0x50, Opcode: "NOP"},
			{Address: 0x60, Opcode: "NOP"},
			{Address: 0x70, Opcode: "FADD", Operands: "R5, R4, R7"},
		},
	}

	defA, useA, distA, regA := nearestLoadUse(shortFn, 0x20)
	if defA != 0x00 || useA != 0x20 || distA != 2 || regA != "R0" {
		t.Fatalf("short_k nearestLoadUse = (0x%x, 0x%x, %d, %q), want (0x0, 0x20, 2, R0)", defA, useA, distA, regA)
	}

	defB, useB, distB, regB := nearestLoadUse(longFn, 0x70)
	if defB != 0x20 || useB != 0x70 || distB != 5 || regB != "R4" {
		t.Fatalf("long_k nearestLoadUse = (0x%x, 0x%x, %d, %q), want (0x20, 0x70, 5, R4)", defB, useB, distB, regB)
	}
	if distA == distB {
		t.Fatalf("distinct kernels reported identical def-use distance %d", distA)
	}

	// Out-of-range image-absolute PC against kernel-relative disassembly must refuse.
	defOOB, useOOB, distOOB, regOOB := nearestLoadUse(longFn, 0x4874d0)
	if defOOB != 0 || useOOB != 0 || distOOB != 0 || regOOB != "" {
		t.Fatalf("out-of-range PC fabricated def-use = (0x%x, 0x%x, %d, %q), want zero", defOOB, useOOB, distOOB, regOOB)
	}

	// End-to-end Analyze control: image-absolute PC must not emit fabricated def-use text.
	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"kernel.sass": []byte(`
Function : k_rel
        /*0000*/ LDG.E R0, [R2] ;
        /*0010*/ FADD R1, R0, R3 ;
        /*0020*/ EXIT ;
`)},
		Code: obsprofcore.CodeFiles{SASS: "kernel.sass"},
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{
				{Type: "stall_scoreboard", Unit: "count"},
				{Type: "stall_math", Unit: "count"},
			},
			Sample: []*profile.Sample{
				{
					Location: []*profile.Location{{Address: 0x4874d0, Line: []profile.Line{{Function: &profile.Function{Name: "k_rel"}}}}},
					Value:    []int64{250, 50},
				},
			},
		},
	}
	rep, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	for _, it := range findings(rep) {
		if it.Rule == "stall-scoreboard" && strings.Contains(it.Finding, "instructions later") {
			t.Errorf("image-absolute PC emitted fabricated def-use distance: %s", it.Finding)
		}
	}
}

func TestPrecedingControlFlowBranchIncludesZeroAndWarpSync(t *testing.T) {
	fn := &isa_sass.Function{Instructions: []isa_sass.Instruction{
		{Address: 0x00, Opcode: "BRA"},
		{Address: 0x10, Opcode: "WARPSYNC"},
		{Address: 0x20, Opcode: "FADD"},
	}}
	if pc, opcode := precedingControlFlowBranch(fn, 0x10); pc != 0 || opcode != "BRA" {
		t.Fatalf("branch at zero = (0x%x, %q), want (0x0, BRA)", pc, opcode)
	}
	if pc, opcode := precedingControlFlowBranch(fn, 0x20); pc != 0x10 || opcode != "WARPSYNC" {
		t.Fatalf("WARPSYNC = (0x%x, %q), want (0x10, WARPSYNC)", pc, opcode)
	}
}

// TestTiedStallsOrderByPC checks that loads with equal stall counts are
// reported in PC order, not in map iteration order.
func TestTiedStallsOrderByPC(t *testing.T) {
	var samples []*profile.Sample
	for _, pc := range []uint64{0x30, 0x20, 0x10} {
		samples = append(samples, &profile.Sample{
			Location: []*profile.Location{{Address: pc}},
			Value:    []int64{100},
			Label:    map[string][]string{"kernel": {"tied"}, "opcode": {"LDG.E"}},
		})
	}
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "stall_mem", Unit: "count"}},
			Sample:     samples,
		},
	}
	want := []uint64{0x10, 0x20, 0x30}
	for range 20 {
		report, err := Analyze(cap)
		if err != nil {
			t.Fatal(err)
		}
		var got []uint64
		for _, item := range findings(report) {
			if strings.HasPrefix(item.Finding, "Memory stalls dominate this load") {
				got = append(got, item.Location.PC)
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("stall PCs = %#x, want %#x", got, want)
		}
	}
}

// TestStallMemOnConsumer checks that a memory stall sampled on the
// instruction that reads a load's result is reported against the load.
// Long-scoreboard stalls land on the consumer, never on the LDG, so a rule
// that looked only at the sampled opcode fired on no uncoalesced kernel.
func TestStallMemOnConsumer(t *testing.T) {
	const sass = `
Function : k06
        /*0000*/ MOV R1, c[0x0][0x28] ;
        /*0010*/ LDG.E.64 R2, [R4.64] ;
        /*0020*/ IADD3 R6, R6, 0x1, RZ ;
        /*0030*/ FADD R0, R3, R0 ;
        /*0040*/ MOV R3, R6 ;
        /*0050*/ FADD R7, R3, R7 ;
        /*0060*/ EXIT ;
`
	tests := []struct {
		name     string
		pc       uint64
		wantLoad bool
	}{
		{"consumer of the load's high half", 0x30, true},
		{"register redefined after the load", 0x50, false},
		{"instruction reading no loaded register", 0x20, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Files: map[string][]byte{"kernel.sass": []byte(sass)},
				Code:  obsprofcore.CodeFiles{SASS: "kernel.sass"},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{
						{Type: "stall_mem", Unit: "count"},
						{Type: "stall_math", Unit: "count"},
					},
					Sample: []*profile.Sample{{
						Location: []*profile.Location{{Address: tt.pc, Line: []profile.Line{{Function: &profile.Function{Name: "k06"}}}}},
						Value:    []int64{900, 100},
					}},
				},
			}
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var got *Item
			for _, item := range findings(report) {
				if item.Rule == "stall-mem" {
					got = &item
				}
			}
			if !tt.wantLoad {
				if got != nil {
					t.Fatalf("stall-mem fired without a load to blame: %s", got.Finding)
				}
				return
			}
			if got == nil {
				t.Fatalf("no stall-mem finding; items: %+v", report.Items)
			}
			if got.Location.PC != 0x10 || !strings.Contains(got.Finding, "on LDG.E.64 at PC 0x0010, waited on by FADD at PC 0x0030") {
				t.Errorf("finding not attributed to the load at 0x10: PC=0x%x %s", got.Location.PC, got.Finding)
			}
		})
	}
}

// TestStallWaitClaimsBarrierOnlyAtBAR checks that a stall_wait sample is
// reported as barrier latency only on or just after a BAR. stall_wait is
// mostly the fixed-latency wait reason, and on a barrier-free FFMA chain or a
// tuned GEMM the rule told the reader to remove barriers there were none of.
func TestStallWaitClaimsBarrierOnlyAtBAR(t *testing.T) {
	const sass = `
Function : k09
        /*0000*/ MOV R1, c[0x0][0x28] ;
        /*0010*/ FFMA R2, R2, R3, R4 ;
        /*0020*/ FFMA R2, R2, R3, R4 ;
        /*0030*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/ FFMA R5, R2, R3, R4 ;
        /*0050*/ EXIT ;
`
	tests := []struct {
		name     string
		disasm   bool
		pc       uint64
		wantRule string
		wantText string
	}{
		{"on the BAR", true, 0x30, "stall-wait", "Barrier synchronization latency"},
		{"just after the BAR", true, 0x40, "stall-wait", "Barrier synchronization latency"},
		{"FFMA chain, no barrier", true, 0x20, "stall-fixed-latency", "no barrier at or just before this instruction"},
		{"no disassembly", false, 0x20, "stall-fixed-latency", "cannot be ruled out"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{
						{Type: "stall_wait", Unit: "count"},
						{Type: "stall_math", Unit: "count"},
					},
					Sample: []*profile.Sample{{
						Location: []*profile.Location{{Address: tt.pc, Line: []profile.Line{{Function: &profile.Function{Name: "k09"}}}}},
						Value:    []int64{900, 100},
						Label:    map[string][]string{"kernel": {"k09"}},
					}},
				},
			}
			if tt.disasm {
				cap.Files = map[string][]byte{"kernel.sass": []byte(sass)}
				cap.Code = obsprofcore.CodeFiles{SASS: "kernel.sass"}
			}
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var got []Item
			for _, item := range findings(report) {
				if item.Rule == "stall-wait" || item.Rule == "stall-fixed-latency" {
					got = append(got, item)
				}
			}
			if len(got) != 1 {
				t.Fatalf("wait findings = %+v, want one", got)
			}
			if got[0].Rule != tt.wantRule || !strings.Contains(got[0].Finding, tt.wantText) {
				t.Errorf("rule %s finding %q, want %s containing %q", got[0].Rule, got[0].Finding, tt.wantRule, tt.wantText)
			}
			if tt.wantRule != "stall-wait" && strings.Contains(got[0].ActionableRecommendation, "barrier synchronization") {
				t.Errorf("recommends barrier work with no barrier: %s", got[0].ActionableRecommendation)
			}
		})
	}
}
