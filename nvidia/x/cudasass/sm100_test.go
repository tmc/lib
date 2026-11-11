package cudasass

import (
	"os"
	"slices"
	"strings"
	"testing"
)

// TestSM100ClassifyInst classifies instructions copied verbatim from real
// ptxas 13.4 output: testdata/sm100a-cta2-13.4.sass, the cta_group::1 build of
// the same source (../cudalowering/testdata/tcgen05.cta1.sm_100a.sass), and
// testdata/sm103a-umma-13.4.sass.
func TestSM100ClassifyInst(t *testing.T) {
	tests := []struct {
		name string
		inst Instruction
		want SM100InstInfo
		ok   bool
	}{
		{
			name: "utchmma_cta1_smem_a",
			inst: Instruction{Opcode: "UTCHMMA", Operands: "gdesc[UR16], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], !UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCHMMA", CTAGroup: 1},
			ok:   true,
		},
		{
			name: "utchmma_cta1_tmem_a",
			inst: Instruction{Opcode: "UTCHMMA", Operands: "tmem[UR9], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCHMMA", CTAGroup: 1, TMEMSourceA: true},
			ok:   true,
		},
		{
			name: "utchmma_2cta_smem_a",
			inst: Instruction{Opcode: "UTCHMMA.2CTA", Operands: "gdesc[UR16], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], !UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCHMMA.2CTA", CTAGroup: 2},
			ok:   true,
		},
		{
			name: "utchmma_2cta_tmem_a",
			inst: Instruction{Opcode: "UTCHMMA.2CTA", Operands: "tmem[UR10], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCHMMA.2CTA", CTAGroup: 2, TMEMSourceA: true},
			ok:   true,
		},
		{
			// kind::mxf4nvf4.block_scale.scale_vec::2X on sm_100a carries
			// no scale-vector modifier.
			name: "utcomma_2cta_scale_vec_2x",
			inst: Instruction{Opcode: "UTCOMMA.2CTA", Operands: "gdesc[UR16], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], tmem[UR12], UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCOMMA.2CTA", CTAGroup: 2, BlockScaled: true},
			ok:   true,
		},
		{
			name: "utcomma_2cta_block16_sm103a",
			inst: Instruction{Opcode: "UTCOMMA.2CTA.BLOCK16", Operands: "gdesc[UR16], gdesc[UR18], tmem[UR6], tmem[UR4], idesc[UR5], tmem[UR12], UPT"},
			want: SM100InstInfo{Kind: SM100UTMMA, Mnemonic: "UTCOMMA.2CTA.BLOCK16", CTAGroup: 2, BlockScaled: true, ScaleVec: 4},
			ok:   true,
		},
		{
			name: "utmaldg_2d",
			inst: Instruction{Opcode: "UTMALDG.2D", Operands: "[UR8], [UR6]"},
			want: SM100InstInfo{Kind: SM100UTMALDG, Mnemonic: "UTMALDG.2D", CTAGroup: 1},
			ok:   true,
		},
		{
			name: "utmastg_2d_scatter4",
			inst: Instruction{Opcode: "UTMASTG.2D.SCATTER4", Operands: "[UR8], [UR16], desc[UR6]"},
			want: SM100InstInfo{Kind: SM100UTMASTG, Mnemonic: "UTMASTG.2D.SCATTER4", CTAGroup: 1},
			ok:   true,
		},
		{
			name: "utccp_2cta",
			inst: Instruction{Opcode: "UTCCP.T.S.2CTA.4x32dp128bit", Operands: "tmem[UR6+0x60], gdesc[UR16]"},
			want: SM100InstInfo{Kind: SM100UTMACP, Mnemonic: "UTCCP.T.S.2CTA.4x32dp128bit", CTAGroup: 2},
			ok:   true,
		},
		{
			name: "utcbar_cta1",
			inst: Instruction{Opcode: "UTCBAR", Operands: "[UR7], URZ"},
			want: SM100InstInfo{Kind: SM100UTMAFlush, Mnemonic: "UTCBAR", CTAGroup: 1},
			ok:   true,
		},
		{
			name: "utcbar_2cta_multicast",
			inst: Instruction{Opcode: "UTCBAR.2CTA.MULTICAST", Operands: "[UR7], URZ, UR11"},
			want: SM100InstInfo{Kind: SM100UTMAFlush, Mnemonic: "UTCBAR.2CTA.MULTICAST", CTAGroup: 2},
			ok:   true,
		},
		{
			name: "ldtm",
			inst: Instruction{Opcode: "LDTM", Operands: "R5, tmem[UR5]"},
			want: SM100InstInfo{Kind: SM100LDTM, Mnemonic: "LDTM"},
			ok:   true,
		},
		{
			name: "sttm",
			inst: Instruction{Opcode: "STTM", Operands: "tmem[UR29], R22"},
			want: SM100InstInfo{Kind: SM100STTM, Mnemonic: "STTM"},
			ok:   true,
		},
		{
			name: "elect",
			inst: Instruction{Opcode: "ELECT", Operands: "P0, URZ, PT"},
			want: SM100InstInfo{Kind: SM100ELECT, Mnemonic: "ELECT"},
			ok:   true,
		},
		{
			name: "utcatomsws_alloc",
			inst: Instruction{Opcode: "UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN", Operands: "UP0, UR4, UR4"},
			want: SM100InstInfo{Kind: SM100Alloc, Mnemonic: "UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN", CTAGroup: 2},
			ok:   true,
		},
		{
			name: "utcatomsws_dealloc",
			inst: Instruction{Opcode: "UTCATOMSWS.AND", Operands: "URZ, UR4"},
			want: SM100InstInfo{Kind: SM100Alloc, Mnemonic: "UTCATOMSWS.AND"},
			ok:   true,
		},
		{
			name: "non_sm100_ffma",
			inst: Instruction{Opcode: "FFMA", Operands: "R0, R1, R2, R3"},
			ok:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := ClassifySM100Inst(tc.inst)
			if ok != tc.ok {
				t.Fatalf("ClassifySM100Inst(%q) ok = %v, want %v", tc.inst.Opcode, ok, tc.ok)
			}
			if got != tc.want {
				t.Errorf("ClassifySM100Inst(%q) = %+v, want %+v", tc.inst.Opcode, got, tc.want)
			}
		})
	}
}

// TestSM100SummarizeAndAuditFunction summarizes and audits
// testdata/sm100a-cta2-13.4.sass, then audits copies with the commit, the
// accumulator readback, the scale copy, or every ELECT removed.
func TestSM100SummarizeAndAuditFunction(t *testing.T) {
	b, err := os.ReadFile("testdata/sm100a-cta2-13.4.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := ParseString(string(b))
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Functions) != 1 {
		t.Fatalf("%d functions, want 1", len(d.Functions))
	}
	fn := *d.Functions[0]

	sum := SummarizeSM100Function(fn)
	if sum.UTMMA != 3 || sum.UTMACP != 1 || sum.UTMACMDFLUSH != 1 || sum.LDTM != 1 || sum.STTM != 0 || sum.ELECT != 4 {
		t.Errorf("unexpected counts: %+v", sum)
	}
	if sum.CTAGroup2 != 3 || sum.CTAGroup1 != 0 {
		t.Errorf("CTA group counts = (1:%d, 2:%d), want (1:0, 2:3)", sum.CTAGroup1, sum.CTAGroup2)
	}
	if sum.BlockScaled != 1 || sum.TMEMSourceA != 1 {
		t.Errorf("BlockScaled=%d TMEMSourceA=%d, want 1, 1", sum.BlockScaled, sum.TMEMSourceA)
	}
	if findings := AuditSM100Function(fn); len(findings) != 0 {
		t.Errorf("AuditSM100Function unexpected findings: %v", findings)
	}

	without := func(kind SM100Kind) Function {
		f := fn
		f.Instructions = slices.DeleteFunc(slices.Clone(fn.Instructions), func(in Instruction) bool {
			info, ok := ClassifySM100Inst(in)
			return ok && info.Kind == kind
		})
		return f
	}
	for _, tt := range []struct {
		remove SM100Kind
		want   string
	}{
		{SM100UTMAFlush, "UTMACMDFLUSH"},
		{SM100LDTM, "LDTM"},
		{SM100UTMACP, "UTMACP"},
		{SM100ELECT, "ELECT"},
	} {
		t.Run("without_"+string(tt.remove), func(t *testing.T) {
			findings := AuditSM100Function(without(tt.remove))
			if !strings.Contains(strings.Join(findings, "\n"), tt.want) {
				t.Errorf("findings %v do not mention %s", findings, tt.want)
			}
		})
	}
}
