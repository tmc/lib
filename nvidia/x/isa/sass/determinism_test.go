package sass

import (
	"strings"
	"testing"
)

func TestAuditDeterminism_CleanAndMutants(t *testing.T) {
	// Clean kernel: uses SR_CTAID.X (block index) to index disjoint rows; no SR_NCTAID, no FP atomics.
	const cleanSASS = `.section .text.rmsnorm_f16
.text.rmsnorm_f16:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ IMAD.WIDE R4, R2, 0x100, R6 ;
/*0020*/ LDG.E.32 R8, [R4.64] ;
/*0030*/ FFMA R10, R8, R8, R10 ;
/*0040*/ STG.E [R4.64], R10 ;
/*0050*/ EXIT ;
`
	d, err := ParseString(cleanSASS)
	if err != nil {
		t.Fatalf("ParseString(clean): %v", err)
	}
	rep := AuditDeterminism(d.Functions[0])
	if !rep.Pass || len(rep.Findings) != 0 {
		t.Fatalf("clean kernel failed AuditDeterminism: %+v", rep.Findings)
	}

	// Mutant 1: replace SR_CTAID.X with SR_NCTAID.X feeding IMAD -> FFMA reduction.
	const taintedSASS = `.section .text.splitk_moe
.text.splitk_moe:
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ IMAD R4, R2, 0x4, RZ ;
/*0020*/ FFMA R10, R4, R8, R10 ;
/*0030*/ EXIT ;
`
	dt, err := ParseString(taintedSASS)
	if err != nil {
		t.Fatalf("ParseString(tainted): %v", err)
	}
	trep := AuditDeterminism(dt.Functions[0])
	if trep.Pass || len(trep.Findings) == 0 {
		t.Fatalf("tainted kernel unexpectedly passed AuditDeterminism")
	}
	if trep.Findings[0].Kind != "grid-tainted-reduction" {
		t.Errorf("got kind %q, want grid-tainted-reduction", trep.Findings[0].Kind)
	}

	// Mutant 2: add non-associative FP atomic REDG.E.ADD.BF16x2.
	const atomicSASS = `.section .text.atomic_reduce
.text.atomic_reduce:
/*0000*/ REDG.E.ADD.BF16x2 [R12.64], R8 ;
/*0010*/ EXIT ;
`
	da, err := ParseString(atomicSASS)
	if err != nil {
		t.Fatalf("ParseString(atomic): %v", err)
	}
	arep := AuditDeterminism(da.Functions[0])
	if arep.Pass || len(arep.Findings) == 0 {
		t.Fatalf("FP atomic kernel unexpectedly passed AuditDeterminism")
	}
	if arep.Findings[0].Kind != "fp-atomic" {
		t.Errorf("got kind %q, want fp-atomic", arep.Findings[0].Kind)
	}
}

func TestAuditDeterminismReachingDefinitions(t *testing.T) {
	for _, tt := range []struct {
		name, body string
		want       string
	}{
		{"later definition", `
/*0000*/ FFMA R10, R2, R8, R10 ;
/*0010*/ S2R R2, SR_NCTAID.X ;`, ""},
		{"register reuse", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ MOV R2, RZ ;
/*0020*/ FFMA R10, R2, R8, R10 ;`, ""},
		{"copied before reuse", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ MOV R3, R2 ;
/*0020*/ MOV R2, RZ ;
/*0030*/ FFMA R10, R3, R8, R10 ;`, "grid-tainted-reduction"},
		{"matching guard", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ @P0 FFMA R10, R2, R8, R10 ;`, ""},
		{"opposite guard", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ @!P0 FFMA R10, R2, R8, R10 ;`, "grid-tainted-reduction"},
		{"predicate rewritten", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ ISETP.NE.U32.AND P0, PT, R5, RZ, PT ;
/*0030*/ @P0 FFMA R10, R2, R8, R10 ;`, "grid-tainted-reduction"},
		{"guarded overwrite", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ FFMA R10, R2, R8, R10 ;`, "grid-tainted-reduction"},
		{"never executed", `
/*0000*/ @!PT S2R R2, SR_NCTAID.X ;
/*0010*/ FFMA R10, R2, R8, R10 ;`, ""},
		{"grid dependent load", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ LDG.E.32 R8, [R2.64] ;
/*0020*/ FFMA R10, R8, R8, R10 ;`, "grid-tainted-reduction"},
		{"join", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 BRA 0x30 ;
/*0020*/ MOV R2, RZ ;
/*0030*/ FFMA R10, R2, R8, R10 ;`, "grid-tainted-reduction"},
		{"both paths overwrite", `
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ @P0 BRA 0x40 ;
/*0020*/ MOV R2, R4 ;
/*0030*/ BRA 0x50 ;
/*0040*/ MOV R2, R5 ;
/*0050*/ FFMA R10, R2, R8, R10 ;`, ""},
		{"back edge", `
/*0000*/ MOV R2, RZ ;
/*0010*/ FFMA R10, R2, R8, R10 ;
/*0020*/ S2R R2, SR_NCTAID.X ;
/*0030*/ @P0 BRA 0x10 ;`, "grid-tainted-reduction"},
		{"unresolved jump", `
/*0000*/ FFMA R10, R2, R8, R10 ;
/*0010*/ S2R R2, SR_NCTAID.X ;
/*0020*/ BRX R8 0x20 ;`, "grid-tainted-reduction"},
		{"returned value", `
/*0000*/ CALL.REL.NOINC 0x30 ;
/*0010*/ FFMA R10, R2, R8, R10 ;
/*0020*/ EXIT ;
/*0030*/ S2R R2, SR_NCTAID.X ;
/*0040*/ RET ;`, "grid-tainted-reduction"},
		{"block index", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ FFMA R10, R2, R8, R10 ;`, "streamk-grid-taint"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d, err := ParseString(".section .text.test\n.text.test:" + tt.body + "\n/*0060*/ EXIT ;\n")
			if err != nil {
				t.Fatal(err)
			}
			rep := AuditDeterminism(d.Functions[0])
			if tt.want == "" {
				if !rep.Pass || len(rep.Findings) != 0 {
					t.Fatalf("unexpected findings: %v", rep.Findings)
				}
				return
			}
			if rep.Pass || len(rep.Findings) != 1 || rep.Findings[0].Kind != tt.want || rep.Findings[0].Opcode != "FFMA" {
				t.Fatalf("findings = %v, want one %s FFMA", rep.Findings, tt.want)
			}
		})
	}
}

func TestDeterminismRowIndex(t *testing.T) {
	for _, tt := range []struct {
		name, body string
		want       bool
	}{
		{"row load", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ IMAD.WIDE R4, R2, 0x40, R6 ;
/*0020*/ LDG.E.32 R8, [R4.64] ;
/*0030*/ FFMA R10, R8, R8, R10 ;
/*0040*/ STG.E [R4.64], R10 ;`, true},
		{"reuse", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ MOV R2, RZ ;
/*0020*/ FFMA R10, R2, R8, R10 ;`, true},
		{"later definition", `
/*0000*/ FFMA R10, R2, R8, R10 ;
/*0010*/ S2R R2, SR_CTAID.Y ;`, true},
		{"matching guard", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ @P0 LDG.E.32 R2, [R2.64] ;
/*0020*/ @P0 FFMA R10, R2, R8, R10 ;`, true},
		{"predicate rewritten", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ ISETP.NE.U32.AND P0, PT, R5, RZ, PT ;
/*0030*/ @P0 FFMA R10, R2, R8, R10 ;`, false},
		{"opposite guard", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ @!P0 FFMA R10, R2, R8, R10 ;`, false},
		{"call before row", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ CALL.REL.NOINC external ;
/*0020*/ LDG.E.32 R2, [R2.64] ;
/*0030*/ FFMA R10, R2, R8, R10 ;`, true},
		{"call before atomic", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ CALL.REL.NOINC external ;
/*0020*/ ATOMG.E.ADD [R2.64], R8 ;`, false},
		{"predicate", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ @P0 MOV R2, RZ ;
/*0020*/ FFMA R10, R2, R8, R10 ;`, false},

		{"back edge", `
/*0000*/ MOV R2, RZ ;
/*0010*/ FFMA R10, R2, R8, R10 ;
/*0020*/ S2R R2, SR_CTAID.Y ;
/*0030*/ @P0 BRA 0x10 ;`, false},

		{"atomic index", `
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ LDG.E.32 R8, [R2.64] ;
/*0020*/ ATOMG.E.ADD [R8.64], R10 ;`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d, err := ParseString(".section .text.test\n.text.test:" + tt.body + "\n/*0050*/ EXIT ;\n")
			if err != nil {
				t.Fatal(err)
			}
			if got := AuditDeterminism(d.Functions[0]); got.Pass != tt.want {
				t.Fatalf("Pass = %v, want %v, findings %v", got.Pass, tt.want, got.Findings)
			}
		})
	}
}

func TestDeterminismSource(t *testing.T) {
	const code = `.section .text.test
.text.test:
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ MOV R2, RZ ;
/*0020*/ S2R R3, SR_NCTAID.Y ;
/*0030*/ S2R R4, SR_CTAID.Y ;
/*0040*/ S2R R5, SR_CTAID.Y ;
/*0050*/ FFMA R10, R3, R8, R10 ;
/*0060*/ FFMA R11, R5, R8, R11 ;
/*0070*/ EXIT ;
`
	d, err := ParseString(code)
	if err != nil {
		t.Fatal(err)
	}
	got := AuditDeterminism(d.Functions[0]).Findings
	if len(got) != 2 {
		t.Fatalf("got %v, want two findings", got)
	}
	for i, tt := range []struct{ kind, want, unrelated string }{
		{"grid-tainted-reduction", "R3, SR_NCTAID.Y", "R2, SR_NCTAID.X"},
		{"streamk-grid-taint", "R5, SR_CTAID.Y", "R4, SR_CTAID.Y"},
	} {
		f := got[i]
		if f.Kind != tt.kind || !strings.Contains(f.Detail, tt.want) || strings.Contains(f.Detail, tt.unrelated) {
			t.Errorf("finding %d = %v, want only %s", i, f, tt.want)
		}
	}
}

func TestDeterminismSplitLoad(t *testing.T) {
	const load = "@!P0 LDG.E R18, desc[UR14][R26.64+0x2]"
	const mix = "@P0 IMAD R18, R29, 0x10000, R28"
	const src = `.section .text.split
.text.split:
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ ISETP.NE.U32.AND P0, PT, R2, RZ, PT ;
/*0020*/ @P0 LDG.E.U16 R28, desc[UR14][R26.64+0x2] ;
/*0030*/ NOP ;
/*0040*/ @P0 LDG.E.U16 R29, desc[UR14][R26.64+0x4] ;
/*0050*/ @!P0 LDG.E R18, desc[UR14][R26.64+0x2] ;
/*0060*/ @P0 IMAD R18, R29, 0x10000, R28 ;
/*0070*/ IMMA.16832.S8.S8 R4, R4.ROW, R18.COL, RZ ;
/*0080*/ FFMA.FTZ R14, R5, R4, R14 ;
/*0090*/ EXIT ;
`
	for _, tt := range []struct {
		name, old, new string
		pass           bool
	}{
		{"word first", "", "", true},
		{"word last", load + " ;\n/*0060*/ " + mix, mix + " ;\n/*0060*/ " + load, true},
		{"reuse low", load + " ;\n/*0060*/ " + mix,
			"@P0 IMAD R28, R29, 0x10000, R28 ;\n/*0060*/ @!P0 LDG.E R28, desc[UR14][R26.64+0x2]", true},
		{"other base", "R26.64+0x4", "R24.64+0x4", false},
		{"other descriptor", "UR14][R26.64+0x4", "UR12][R26.64+0x4", false},
		{"other bytes", "0x4]", "0x6]", false},
		{"wrong width", "U16 R28", "U8 R28", false},
		{"different factor", "0x10000", "0x100", false},
		{"same predicate", "@!P0 LDG", "@P0 LDG", false},
		{"different predicate", "@!P0 LDG", "@!P1 LDG", false},
		{"overwritten address", "NOP", "MOV R26, RZ", false},
		{"overwritten high word", "NOP", "MOV R27, RZ", false},
		{"overwritten descriptor", "NOP", "UMOV UR15, URZ", false},
		{"overwritten half", "NOP", "MOV R28, RZ", false},
		{"overwritten predicate", "NOP", "ISETP.EQ.U32.AND P0, PT, R2, RZ, PT", false},
		{"intervening store", "NOP", "STG.E [R6.64], R2", false},
		{"opaque instruction", "NOP", "NEWOP R2, R3", false},
		{"atomic", "FFMA.FTZ R14, R5, R4, R14", "ATOMG.E.ADD [R8.64], R4", false},
		{"grid dependency", "SR_CTAID.Y", "SR_NCTAID.X", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			text := strings.Replace(src, tt.old, tt.new, 1)
			if tt.old != "" && text == src {
				t.Fatal("unchanged fixture")
			}
			dst := 18
			if tt.name == "reuse low" {
				text = strings.Replace(text, "R18.COL", "R28.COL", 1)
				dst = 28
			}
			d, err := ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			want := tt.pass || tt.name == "atomic" || tt.name == "grid dependency"
			if got := splitLoad(d.Functions[0].Instructions, 6, Register{Class: GPR, Num: dst}); got != want {
				t.Fatalf("splitLoad = %t, want %t", got, want)
			}
			if got := AuditDeterminism(d.Functions[0]); got.Pass != tt.pass {
				t.Fatalf("pass = %t, want %t: %v", got.Pass, tt.pass, got.Findings)
			}
		})
	}
}
