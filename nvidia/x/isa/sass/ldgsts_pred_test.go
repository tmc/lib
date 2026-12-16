package sass

import "testing"

func TestAuditLDGSTSPredication(t *testing.T) {
	const unguardedSASS = `.section .text.dense_q8_d2r_kernel
.text.dense_q8_d2r_kernel:
/*0000*/ LDGSTS.E.BYPASS.128 [R4], [R6.64] ;
/*0010*/ @PT LDGSTS.E.128 [R4], [R6.64] ;
/*0020*/ EXIT ;
`
	d, err := ParseString(unguardedSASS)
	if err != nil {
		t.Fatal(err)
	}
	rep := AuditLDGSTSPredication(d.Functions[0])
	if rep.Pass || len(rep.Findings) != 2 {
		t.Fatalf("unguarded LDGSTS: got pass=%v findings=%d, want fail with 2 findings", rep.Pass, len(rep.Findings))
	}

	const guardedSASS = `.section .text.dense_q8_d2r_safe
.text.dense_q8_d2r_safe:
/*0000*/ @P0 LDGSTS.E.BYPASS.128 [R4], [R6.64] ;
/*0010*/ LDGSTS.E.128.ZFILL [R4], [R6.64], P1 ;
/*0020*/ EXIT ;
`
	dg, err := ParseString(guardedSASS)
	if err != nil {
		t.Fatal(err)
	}
	grep := AuditLDGSTSPredication(dg.Functions[0])
	if !grep.Pass || len(grep.Findings) != 0 {
		t.Fatalf("guarded LDGSTS unexpectedly failed: %+v", grep.Findings)
	}
}

func TestAuditDeterminism_StreamKGridTaint(t *testing.T) {
	const streamkFixup = `.section .text.mul_mat_q_fixup
.text.mul_mat_q_fixup:
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ IMAD R4, R2, 0x4, R6 ;
/*0020*/ STG.E [R4.64], R8 ;
/*0030*/ EXIT ;
`
	d, err := ParseString(streamkFixup)
	if err != nil {
		t.Fatal(err)
	}
	rep := AuditDeterminism(d.Functions[0])
	if rep.Pass || len(rep.Findings) == 0 || rep.Findings[0].Kind != "streamk-grid-taint" {
		t.Fatalf("SR_NCTAID fixup: got %+v, want streamk-grid-taint", rep.Findings)
	}

	const splitKY = `.section .text.splitk_y
.text.splitk_y:
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ IMAD R4, R2, 0x4, R6 ;
/*0020*/ ATOMG.E.ADD [R4.64], R8 ;
/*0030*/ EXIT ;
`
	dy, err := ParseString(splitKY)
	if err != nil {
		t.Fatal(err)
	}
	yrep := AuditDeterminism(dy.Functions[0])
	if yrep.Pass || len(yrep.Findings) == 0 || yrep.Findings[0].Kind != "streamk-grid-taint" {
		t.Fatalf("SR_CTAID.Y atomic: got %+v, want streamk-grid-taint", yrep.Findings)
	}

	const clean2D = `.section .text.matmul_2d
.text.matmul_2d:
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ IMAD.WIDE R4, R2, 0x100, R6 ;
/*0020*/ LDG.E.32 R8, [R4.64] ;
/*0030*/ STG.E [R4.64], R8 ;
/*0040*/ EXIT ;
`
	dc, err := ParseString(clean2D)
	if err != nil {
		t.Fatal(err)
	}
	crep := AuditDeterminism(dc.Functions[0])
	if !crep.Pass {
		t.Fatalf("clean 2D kernel failed: %+v", crep.Findings)
	}

	// Regression test: SR_CTAID.Y + SR_NCTAID.X -> IADD3 -> ATOMG.E.ADD.F32.FTZ.RN
	// must emit streamk-grid-taint in addition to fp-atomic.
	const gridFPAtomic = `.section .text.streamk_fp_atomic
.text.streamk_fp_atomic:
/*0000*/ S2R R2, SR_CTAID.Y ;
/*0010*/ S2R R3, SR_NCTAID.X ;
/*0020*/ IADD3 R4, R2, R3, RZ ;
/*0030*/ ATOMG.E.ADD.F32.FTZ.RN [R4.64], R8 ;
/*0040*/ EXIT ;
`
	dfp, err := ParseString(gridFPAtomic)
	if err != nil {
		t.Fatal(err)
	}
	fprep := AuditDeterminism(dfp.Functions[0])
	hasStreamK := false
	for _, f := range fprep.Findings {
		if f.Kind == "streamk-grid-taint" {
			hasStreamK = true
		}
	}
	if !hasStreamK {
		t.Fatalf("grid-tainted FP atomic findings = %+v, want streamk-grid-taint", fprep.Findings)
	}
}
