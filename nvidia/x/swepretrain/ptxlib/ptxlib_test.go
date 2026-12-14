package ptxlib_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/swepretrain/ptxlib"
)

func TestAllSnippetsContract(t *testing.T) {
	snippets := ptxlib.AllSnippets()
	wantNames := []string{
		"fast_math",
		"stmatrix",
		"red_global_vec",
		"cp_async_pipeline",
		"tma_1d_bulk_copy",
		"mxfp8_qmma_sf_16832",
	}
	if len(snippets) != len(wantNames) {
		t.Fatalf("AllSnippets() count = %d, want %d", len(snippets), len(wantNames))
	}
	for i, s := range snippets {
		t.Run(s.Name, func(t *testing.T) {
			if s.Name != wantNames[i] {
				t.Errorf("snippet[%d].Name = %q, want %q", i, s.Name, wantNames[i])
			}
			if s.MinArch < 800 {
				t.Errorf("MinArch = %d, want >= 800", s.MinArch)
			}
			if strings.TrimSpace(s.PreventsSmell) == "" {
				t.Error("PreventsSmell is empty")
			}
			if len(s.WantOpcodes) == 0 {
				t.Error("WantOpcodes is empty")
			}
			if !slices.Contains(s.ForbidOpcodes, "CALL.REL.NOINC") {
				t.Errorf("ForbidOpcodes = %v, want CALL.REL.NOINC", s.ForbidOpcodes)
			}
			if strings.TrimSpace(s.Source) == "" {
				t.Error("Source is empty")
			}
			if s.MinArch >= 1200 && !strings.Contains(s.Source, "__CUDA_ARCH__ >= 1200") {
				t.Errorf("MinArch=%d snippet missing __CUDA_ARCH__ >= 1200 guard", s.MinArch)
			}
		})
	}
}

func TestComposeDeduplicatesAndGuards(t *testing.T) {
	got := ptxlib.Compose(ptxlib.FastMath(), ptxlib.StMatrix(), ptxlib.FastMath())
	if !strings.HasPrefix(got, "#ifndef PTXLIB_SM121_HELPERS_H\n#define PTXLIB_SM121_HELPERS_H\n") {
		t.Fatalf("missing header guard prefix in:\n%s", got)
	}
	if !strings.HasSuffix(got, "#endif // PTXLIB_SM121_HELPERS_H\n") {
		t.Fatalf("missing header guard suffix in:\n%s", got)
	}
	if n := strings.Count(got, "float fast_rcp_ftz("); n != 1 {
		t.Errorf("fast_rcp_ftz definition count = %d, want 1", n)
	}
	if n := strings.Count(got, "void stmatrix_m8n8_x4_trans("); n != 1 {
		t.Errorf("stmatrix_m8n8_x4_trans definition count = %d, want 1", n)
	}
}

func TestPresets(t *testing.T) {
	tests := []struct {
		name      string
		preset    ptxlib.Preset
		wantFlags []string
		wantNVCC  []string
		wantErr   bool
	}{
		{
			name:   "fast_math_default_arch",
			preset: ptxlib.FastMathPreset(""),
			wantFlags: []string{
				"--gpu-architecture=sm_121a",
				"--use_fast_math",
				"--ftz=true",
				"--prec-div=false",
				"--prec-sqrt=false",
				"--fmad=true",
			},
			wantNVCC: []string{
				"-arch=sm_121a",
				"--use_fast_math",
				"-ftz=true",
				"-prec-div=false",
				"-prec-sqrt=false",
				"-fmad=true",
			},
		},
		{
			name:   "fast_math_maxregs_128",
			preset: ptxlib.FastMathPreset("sm_121a").WithMaxRegs(128).WithExtraFlags("-lineinfo"),
			wantFlags: []string{
				"--gpu-architecture=sm_121a",
				"--use_fast_math",
				"--ftz=true",
				"--prec-div=false",
				"--prec-sqrt=false",
				"--fmad=true",
				"--maxrregcount=128",
				"-lineinfo",
			},
			wantNVCC: []string{
				"-arch=sm_121a",
				"--use_fast_math",
				"-ftz=true",
				"-prec-div=false",
				"-prec-sqrt=false",
				"-fmad=true",
				"-maxrregcount=128",
				"-lineinfo",
			},
		},
		{
			name:   "fast_div_only_default_arch",
			preset: ptxlib.FastDivOnlyPreset(""),
			wantFlags: []string{
				"--gpu-architecture=sm_121a",
				"--ftz=true",
				"--prec-div=false",
				"--prec-sqrt=true",
				"--fmad=true",
			},
			wantNVCC: []string{
				"-arch=sm_121a",
				"-ftz=true",
				"-prec-div=false",
				"-prec-sqrt=true",
				"-fmad=true",
			},
		},
		{
			name:   "ieee_exact_default_arch",
			preset: ptxlib.IEEEExactPreset(""),
			wantFlags: []string{
				"--gpu-architecture=sm_121a",
				"--ftz=false",
				"--prec-div=true",
				"--prec-sqrt=true",
				"--fmad=false",
			},
			wantNVCC: []string{
				"-arch=sm_121a",
				"-ftz=false",
				"-prec-div=true",
				"-prec-sqrt=true",
				"-fmad=false",
			},
		},
		{
			name: "contradictory_fast_math_and_prec_div",
			preset: ptxlib.Preset{
				Name:     "bad",
				Arch:     "sm_121a",
				FastMath: true,
				FTZ:      true,
				PrecDiv:  true,
			},
			wantErr: true,
		},
		{
			name:    "invalid_arch",
			preset:  ptxlib.FastMathPreset("gfx942"),
			wantErr: true,
		},
		{
			name:    "negative_max_regs",
			preset:  ptxlib.FastMathPreset("sm_121a").WithMaxRegs(-1),
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.preset.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() err = %v, wantErr = %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if got := tc.preset.Flags(); !slices.Equal(got, tc.wantFlags) {
				t.Errorf("Flags() =\n  %v\nwant\n  %v", got, tc.wantFlags)
			}
			if got := tc.preset.NVCCFlags(); !slices.Equal(got, tc.wantNVCC) {
				t.Errorf("NVCCFlags() =\n  %v\nwant\n  %v", got, tc.wantNVCC)
			}
		})
	}
}

func TestVerifySASS(t *testing.T) {
	// Synthetic minimal opcode tokens (no real disassembled cubin listings).
	cleanSynthetic := strings.Join([]string{
		"MUFU.EX2",
		"MUFU.RCP",
		"STSM.16.MT88.4",
		"REDG.E.ADD.F32x2",
		"REDG.E.ADD.F32x4",
		"LDGSTS.E.BYPASS.LTC128B.128",
		"DEPBAR.LE",
		"UBLKCP.S.G",
		"QMMA.SF.16832.F32.E4M3.E4M3.E8",
	}, "\n")

	if err := ptxlib.VerifySASS(cleanSynthetic, ptxlib.AllSnippets()...); err != nil {
		t.Fatalf("VerifySASS(cleanSynthetic) unexpected error: %v", err)
	}

	// RED mutation tests: verify each failure mode is genuinely caught.
	redCases := []struct {
		name    string
		disasm  string
		wantSub string
	}{
		{
			name:    "empty",
			disasm:  "",
			wantSub: "empty disassembly",
		},
		{
			name:    "injected_call_rel_noinc",
			disasm:  cleanSynthetic + "\nCALL.REL.NOINC",
			wantSub: "CALL.REL.NOINC",
		},
		{
			name:    "missing_stsm",
			disasm:  strings.ReplaceAll(cleanSynthetic, "STSM.16.MT88.4", "STS.U16"),
			wantSub: "STSM.16.MT88.4",
		},
		{
			name:    "missing_redg_v2",
			disasm:  strings.ReplaceAll(cleanSynthetic, "REDG.E.ADD.F32x2", "REDG.E.ADD.F32"),
			wantSub: "REDG.E.ADD.F32x2",
		},
		{
			name:    "missing_qmma_sf",
			disasm:  strings.ReplaceAll(cleanSynthetic, "QMMA.SF.16832.F32.E4M3.E4M3.E8", "HMMA.16816"),
			wantSub: "QMMA.SF.16832",
		},
	}

	for _, tc := range redCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ptxlib.VerifySASS(tc.disasm, ptxlib.AllSnippets()...)
			if err == nil {
				t.Fatalf("VerifySASS(%s) succeeded, want error containing %q", tc.name, tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("VerifySASS(%s) err = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}

func TestVerificationHarnessSource(t *testing.T) {
	src := ptxlib.VerificationHarnessSource()
	for _, want := range []string{
		"probe_fast_math",
		"probe_stmatrix",
		"probe_red_global_vec",
		"probe_cp_async_pipeline",
		"probe_tma_1d_bulk_copy",
		"probe_mxfp8_qmma_sf_16832",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("VerificationHarnessSource() missing probe kernel %q", want)
		}
	}
}
