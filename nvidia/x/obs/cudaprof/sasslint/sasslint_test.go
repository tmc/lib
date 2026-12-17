package sasslint_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

func TestParsePTXAS(t *testing.T) {
	const wantArch = "sm_121a"
	input := `
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'fa2_fwd_bf16' for 'sm_121a'
ptxas info    : Function properties for fa2_fwd_bf16
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 49152 bytes smem, 380 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compiling entry function 'bwd_fused_v2' for 'sm_121a'
ptxas info    : Function properties for bwd_fused_v2
    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 129 registers, 32768 bytes smem, 412 bytes cmem[0]
`
	got := sasslint.ParsePTXAS(input)
	if len(got) != 2 {
		t.Fatalf("len(ParsePTXAS) = %d, want 2", len(got))
	}

	k0 := got[0]
	if k0.Kernel != "fa2_fwd_bf16" || k0.Arch != wantArch || k0.Registers != 128 || k0.SmemBytes != 49152 || k0.HasSpills() {
		t.Errorf("k0 = %+v, unexpected fields", k0)
	}
	if k0.CmemBytes[0] != 380 || k0.CmemBytes[2] != 16 {
		t.Errorf("k0.CmemBytes = %v, want {0:380, 2:16}", k0.CmemBytes)
	}

	k1 := got[1]
	if k1.Kernel != "bwd_fused_v2" || k1.Registers != 129 || k1.StackFrame != 32 || k1.SpillStores != 16 || k1.SpillLoads != 24 || !k1.HasSpills() {
		t.Errorf("k1 = %+v, unexpected fields", k1)
	}
}

func TestParseSASS(t *testing.T) {
	input := `
	.headerflags	@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM121 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM121)"
//--------------------- .text.synth_kernel --------------------------
	/*0000*/                   HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
	/*0010*/                   QMMA.SF.16832.F32.E2M1.E2M1 R16, R20, R24, R16 ;
	/*0020*/                   OMMA.16816.F32 R28, R30, R32, R28 ;
	/*0030*/                   LDSM.16.M88.4 R8, [R2] ;
	/*0040*/                   STSM.16.M88.4 [R2], R8 ;
	/*0050*/                   STS.U16 [R2+0x4], R5 ;
	/*0060*/                   LDGSTS.E.BYPASS.LTC128B.128 [R4], [R6.64] ;
	/*0070*/                   REDG.E.ADD.F32.FTZ.RN [R6.64], R4 ;
	/*0080*/                   REDG.E.ADD.F32.V4.FTZ.RN [R6.64], R8 ;
	/*0090*/                   BAR.SYNC 0x0 ;
	/*00a0*/                   DEPBAR.LE SB0, 0x0 ;
	/*00b0*/                   DEPBAR.LE SB0, 0x1 ;
	/*00c0*/              @P0  CALL.REL.NOINC __cuda_sm70_div_f32_rn ;
	/*00d0*/             @!P1  BRA .L_x_0 ;
	/*00e0*/                   UTMALDG.2D [R4], [UR4], R10, R12 ;
	/*00f0*/                   UBLKCP.G2S [R4], [UR4] ;
	/*0100*/                   NOP ;
	/*0110*/                   EXIT ;
`
	got := sasslint.ParseSASS(input)
	if len(got) != 1 {
		t.Fatalf("len(ParseSASS) = %d, want 1", len(got))
	}
	s := got[0]
	if s.Kernel != "synth_kernel" {
		t.Errorf("Kernel = %q, want synth_kernel", s.Kernel)
	}
	const wantArch = "sm_121"
	if s.Arch != wantArch {
		t.Errorf("Arch = %q, want %s", s.Arch, wantArch)
	}
	if s.Instructions != 17 || s.NOPs != 1 {
		t.Errorf("Instructions=%d NOPs=%d, want 17, 1", s.Instructions, s.NOPs)
	}
	checks := []struct {
		name string
		got  int
		want int
	}{
		{"HMMA", s.HMMA, 1},
		{"QMMA", s.QMMA, 1},
		{"OMMA", s.OMMA, 1},
		{"LDSM", s.LDSM, 1},
		{"STSM", s.STSM, 1},
		{"STSU16", s.STSU16, 1},
		{"LDGSTS", s.LDGSTS, 1},
		{"REDG", s.REDG, 2},
		{"REDGScalarF32", s.REDGScalarF32, 1},
		{"REDGVecF32", s.REDGVecF32, 1},
		{"BarSync", s.BarSync, 1},
		{"DepBarLE0", s.DepBarLE0, 1},
		{"DepBarNonZero", s.DepBarNonZero, 1},
		{"CallRelNoinc", s.CallRelNoinc, 1},
		{"BRA", s.BRA, 1},
		{"TMA", s.TMA, 2},
	}
	for _, tc := range checks {
		if tc.got != tc.want {
			t.Errorf("%s = %d, want %d", tc.name, tc.got, tc.want)
		}
	}
}

func TestMissingArchitecture(t *testing.T) {
	for _, arch := range []string{"", "sm_999", "sm_121bogus"} {
		p := sasslint.Lint(sasslint.Input{Arch: arch}).Profile
		if p.Arch != arch || p.SupportsSTSM || p.ResidentBlocks(128, 256) != 0 {
			t.Errorf("arch %q: unexpected profile %+v", arch, p)
		}
	}
}

func TestArchProfiles(t *testing.T) {
	sm80 := sasslint.ProfileForArch("sm_80")
	if sm80.SupportsSTSM || sm80.SupportsWGMMA || sm80.SupportsTCGen05 || sm80.SupportsTMA || sm80.SupportsREDGVec {
		t.Errorf("sm_80 unexpected capabilities: %+v", sm80)
	}

	sm90 := sasslint.ProfileForArch("sm_90a")
	if !sm90.SupportsWGMMA || !sm90.SupportsSTSM || !sm90.SupportsTMA || sm90.SupportsTCGen05 {
		t.Errorf("sm_90a unexpected capabilities: %+v", sm90)
	}

	sm121 := sasslint.ProfileForArch("sm_121a")
	if sm121.SupportsWGMMA || sm121.SupportsTCGen05 {
		t.Fatalf("sm_121a must never advertise wgmma or tcgen05: %+v", sm121)
	}
	if !sm121.SupportsSTSM || !sm121.SupportsREDGVec || !sm121.SupportsQMMASF || !sm121.SupportsTMA {
		t.Errorf("sm_121a missing expected capabilities: %+v", sm121)
	}

	// Verify 128 vs 129 register occupancy cliff at block=256 on sm_121a.
	if b128 := sm121.ResidentBlocks(128, 256); b128 != 2 {
		t.Errorf("ResidentBlocks(128, 256) = %d, want 2", b128)
	}
	if b129 := sm121.ResidentBlocks(129, 256); b129 != 1 {
		t.Errorf("ResidentBlocks(129, 256) = %d, want 1", b129)
	}
	boundary, overBy, cur, bound := sm121.RegCliff(129, 256, 4)
	if boundary != 128 || overBy != 1 || cur != 1 || bound != 2 {
		t.Errorf("RegCliff(129, 256, 4) = (%d, %d, %d, %d), want (128, 1, 1, 2)", boundary, overBy, cur, bound)
	}
	if _, over, _, _ := sm121.RegCliff(128, 256, 4); over != 0 {
		t.Errorf("RegCliff(128, 256, 4) overBy = %d, want 0", over)
	}
}

// syntheticCleanFA2Fwd builds a minimal synthetic clean fa2_fwd baseline
// (128 regs, 0 spills, 0 calls, wait_group 1, STSM + LDSM + HMMA, loop BRA).
func syntheticCleanFA2Fwd() (ptxas, sass string) {
	ptxas = `
ptxas info    : Compiling entry function 'fa2_fwd' for 'sm_121a'
ptxas info    : Function properties for fa2_fwd
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 49152 bytes smem, 380 bytes cmem[0]
`
	var sb strings.Builder
	sb.WriteString("//--------------------- .text.fa2_fwd --------------------------\n")
	for i := 0; i < 8; i++ {
		sb.WriteString("\tLDGSTS.E.BYPASS.128 [R4], [R6.64] ;\n")
	}
	sb.WriteString("\tDEPBAR.LE SB0, 0x1 ;\n")
	sb.WriteString("\tBAR.SYNC 0x0 ;\n")
	for i := 0; i < 16; i++ {
		sb.WriteString("\tLDSM.16.M88.4 R8, [R2] ;\n")
	}
	for i := 0; i < 32; i++ {
		sb.WriteString("\tHMMA.16816.F32.BF16 R16, R8, R12, R16 ;\n")
	}
	for i := 0; i < 8; i++ {
		sb.WriteString("\tSTSM.16.M88.4 [R2], R16 ;\n")
	}
	sb.WriteString("\tBAR.SYNC 0x0 ;\n")
	sb.WriteString("\t@P0 BRA .L_loop ;\n")
	sb.WriteString("\tDEPBAR.LE SB0, 0x0 ;\n")
	sb.WriteString("\tEXIT ;\n")
	return ptxas, sb.String()
}

func TestCleanFA2FwdZeroFalseAlarms(t *testing.T) {
	ptxas, sass := syntheticCleanFA2Fwd()
	reports := sasslint.LintText("sm_121a", ptxas, sass, sasslint.WithBlockThreads(256), sasslint.WithDeclaredFLOPs(1e10))
	if len(reports) != 1 {
		t.Fatalf("len(reports) = %d, want 1", len(reports))
	}
	rep := reports[0]
	if !rep.Pass() || len(rep.HighSeverity()) != 0 {
		t.Fatalf("clean fa2_fwd produced unexpected high-severity findings: %+v", rep.HighSeverity())
	}
	if len(rep.Findings) != 0 {
		t.Fatalf("clean fa2_fwd produced unexpected findings: %+v", rep.Findings)
	}
}

func TestREDMutations(t *testing.T) {
	basePTXAS, baseSASS := syntheticCleanFA2Fwd()

	repeatLines := func(line string, n int) string {
		var sb strings.Builder
		for i := 0; i < n; i++ {
			sb.WriteString("\t")
			sb.WriteString(line)
			sb.WriteString("\n")
		}
		return sb.String()
	}

	tests := []struct {
		name           string
		arch           string
		ptxas          string
		sass           string
		opts           []sasslint.Option
		wantRule       sasslint.RuleID
		wantHintSubstr string
		forbidHintSub  []string
	}{
		{
			name:           "inject_CALL_REL_NOINC_swiglu",
			arch:           "sm_121a",
			ptxas:          basePTXAS,
			sass:           baseSASS + "\tCALL.REL.NOINC __cuda_sm70_div_f32_rn ;\n",
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleHotCallSlowpath,
			wantHintSubstr: "rcp.approx.ftz.f32",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:           "inject_64_STS_U16_bwd_fused_v2_sm121a",
			arch:           "sm_121a",
			ptxas:          basePTXAS,
			sass:           strings.ReplaceAll(baseSASS, "STSM.16.M88.4 [R2], R16 ;", "NOP ;") + repeatLines("STS.U16 [R2+0x2], R5 ;", 64),
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleScalarSmemStoreNearMMA,
			wantHintSubstr: "stmatrix.sync.aligned",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:           "inject_64_STS_U16_sm80_no_stmatrix_hint",
			arch:           "sm_80",
			ptxas:          strings.ReplaceAll(basePTXAS, "sm_121a", "sm_80"),
			sass:           strings.ReplaceAll(baseSASS, "STSM.16.M88.4 [R2], R16 ;", "NOP ;") + repeatLines("STS.U16 [R2+0x2], R5 ;", 64),
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleScalarSmemStoreNearMMA,
			wantHintSubstr: "STS.64/STS.128",
			forbidHintSub:  []string{"stmatrix.sync.aligned", "wgmma", "tcgen05"},
		},
		{
			name:           "inject_16_REDG_F32_bwd_fused_v2",
			arch:           "sm_121a",
			ptxas:          basePTXAS,
			sass:           baseSASS + repeatLines("REDG.E.ADD.F32.FTZ.RN [R6.64], R4 ;", 16),
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleScalarGlobalReduction,
			wantHintSubstr: "red.global.v2.f32.add",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:  "inject_15_BAR_SYNC_11_DEPBAR_LE_0_cce",
			arch:  "sm_121a",
			ptxas: basePTXAS,
			sass: strings.ReplaceAll(baseSASS, "DEPBAR.LE SB0, 0x1 ;", "DEPBAR.LE SB0, 0x0 ;") +
				repeatLines("BAR.SYNC 0x0 ;", 13) +
				repeatLines("DEPBAR.LE SB0, 0x0 ;", 9),
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleExcessiveBarriers,
			wantHintSubstr: "cp.async.wait_group",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:           "inject_129_reg_cliff_fa2_fwd",
			arch:           "sm_121a",
			ptxas:          strings.ReplaceAll(basePTXAS, "Used 128 registers", "Used 129 registers"),
			sass:           baseSASS,
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleOccupancyRegCliff,
			wantHintSubstr: "--maxrregcount=128",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:           "inject_register_spills",
			arch:           "sm_121a",
			ptxas:          strings.ReplaceAll(basePTXAS, "0 bytes spill stores, 0 bytes spill loads", "16 bytes spill stores, 16 bytes spill loads"),
			sass:           baseSASS,
			opts:           []sasslint.Option{sasslint.WithBlockThreads(256)},
			wantRule:       sasslint.RuleOccupancyRegCliff,
			wantHintSubstr: "spills",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:  "inject_fp32_fma_DCE_static",
			arch:  "sm_121a",
			ptxas: "ptxas info : Compiling entry function 'fp32_fma' for 'sm_121a'\nptxas info : Used 8 registers, 0 bytes smem\n",
			sass: `
//--------------------- .text.fp32_fma --------------------------
	/*0000*/ MOV R1, c[0x0][0x28] ;
	/*0010*/ S2R R0, SR_TID.X ;
	/*0020*/ FFMA R2, R0, R0, R0 ;
	/*0030*/ EXIT ;
`,
			opts:           []sasslint.Option{sasslint.WithDeclaredFLOPs(1e12)},
			wantRule:       sasslint.RulePossibleDCE,
			wantHintSubstr: "dead-code-eliminated",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
		{
			name:  "inject_fp32_fma_DCE_229_TFLOPS_peak",
			arch:  "sm_121a",
			ptxas: "ptxas info : Compiling entry function 'fp32_fma' for 'sm_121a'\nptxas info : Used 8 registers, 0 bytes smem\n",
			sass: `
//--------------------- .text.fp32_fma --------------------------
	/*0000*/ MOV R1, c[0x0][0x28] ;
	/*0010*/ EXIT ;
`,
			opts:           []sasslint.Option{sasslint.WithThroughputCheck(229.0, 40.0)},
			wantRule:       sasslint.RulePossibleDCE,
			wantHintSubstr: "dead-code-eliminated",
			forbidHintSub:  []string{"wgmma", "tcgen05"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reports := sasslint.LintText(tc.arch, tc.ptxas, tc.sass, tc.opts...)
			if len(reports) != 1 {
				t.Fatalf("len(reports) = %d, want 1", len(reports))
			}
			rep := reports[0]
			if rep.Pass() {
				t.Fatalf("expected RED mutation %s to fail Pass(), got findings: %+v", tc.name, rep.Findings)
			}
			if !rep.HasRule(tc.wantRule) {
				t.Fatalf("expected rule %s, got findings: %+v", tc.wantRule, rep.Findings)
			}
			matched := false
			for _, f := range rep.Findings {
				for _, bad := range tc.forbidHintSub {
					if strings.Contains(strings.ToLower(f.Hint), strings.ToLower(bad)) {
						t.Errorf("finding %s hint %q illegally mentions %q on %s", f.Rule, f.Hint, bad, tc.arch)
					}
				}
				if f.Rule == tc.wantRule {
					if f.Severity != sasslint.SeverityError {
						t.Errorf("finding %s severity = %s, want error", f.Rule, f.Severity)
					}
					if tc.wantHintSubstr != "" && !strings.Contains(f.Hint, tc.wantHintSubstr) {
						t.Errorf("finding %s hint = %q, want substring %q", f.Rule, f.Hint, tc.wantHintSubstr)
					}
					matched = true
				}
			}
			if !matched {
				t.Fatalf("rule %s not matched in findings", tc.wantRule)
			}
		})
	}
}

func TestVectorizedREDGDoesNotTriggerScalarRule(t *testing.T) {
	_, baseSASS := syntheticCleanFA2Fwd()
	var sb strings.Builder
	sb.WriteString(baseSASS)
	for i := 0; i < 16; i++ {
		sb.WriteString("\tREDG.E.ADD.F32.V4.FTZ.RN [R6.64], R8 ;\n")
	}
	reports := sasslint.LintText("sm_121a", "", sb.String())
	if len(reports) != 1 {
		t.Fatalf("len(reports) = %d, want 1", len(reports))
	}
	if reports[0].HasRule(sasslint.RuleScalarGlobalReduction) {
		t.Fatalf("vectorized REDG.V4 falsely triggered scalar_global_reduction: %+v", reports[0].Findings)
	}
	if reports[0].SASS.REDGVecF32 != 16 || reports[0].SASS.REDGScalarF32 != 0 {
		t.Errorf("REDGVecF32=%d REDGScalarF32=%d, want 16, 0", reports[0].SASS.REDGVecF32, reports[0].SASS.REDGScalarF32)
	}
}

func TestMultiKernelPairing(t *testing.T) {
	ptxas := `
ptxas info : Compiling entry function 'k_clean' for 'sm_121a'
ptxas info : Used 64 registers, 0 bytes smem
ptxas info : Compiling entry function 'k_call' for 'sm_121a'
ptxas info : Used 64 registers, 0 bytes smem
`
	sass := `
//--------------------- .text.k_clean --------------------------
	FFMA R2, R0, R1, R2 ;
	EXIT ;
//--------------------- .text.k_call --------------------------
	CALL.REL.NOINC __cuda_div_f32 ;
	EXIT ;
`
	reports := sasslint.LintText("sm_121a", ptxas, sass)
	if len(reports) != 2 {
		t.Fatalf("len(reports) = %d, want 2", len(reports))
	}
	if !reports[0].Pass() || reports[0].Kernel != "k_clean" {
		t.Errorf("reports[0] = %+v, want clean k_clean", reports[0])
	}
	if reports[1].Pass() || reports[1].Kernel != "k_call" || !reports[1].HasRule(sasslint.RuleHotCallSlowpath) {
		t.Errorf("reports[1] = %+v, want hot_call_slowpath on k_call", reports[1])
	}
	_ = fmt.Sprint(reports[1].Findings)
}

func TestParseSASSIgnoresSystemdStderr(t *testing.T) {
	input := `Running as unit: run-r1234.scope; invocation ID: abcdef0123456789
	// .text.k_sample
	/*0000*/ LDC R1, c[0x0][0x37c] ;
	/*0010*/ LOP3.LUT R5, R3, 0x70, R0, 0x78, !PT ;
	/*0020*/ EXIT ;
`
	stats := sasslint.ParseSASS(input)
	if len(stats) != 1 {
		t.Fatalf("got %d kernels (%+v), want 1", len(stats), stats)
	}
	if stats[0].Kernel != "k_sample" {
		t.Fatalf("got kernel %q, want k_sample", stats[0].Kernel)
	}
	if _, bad := stats[0].OpcodeCounts["RUNNING"]; bad {
		t.Fatalf("systemd stderr leaked into OpcodeCounts: %+v", stats[0].OpcodeCounts)
	}
	if stats[0].Instructions != 3 {
		t.Fatalf("got %d instructions, want 3", stats[0].Instructions)
	}
}
