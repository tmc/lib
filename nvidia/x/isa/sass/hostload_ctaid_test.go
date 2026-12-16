package sass

import (
	"strings"
	"testing"
)

func TestAuditNonCoherentHostLoad(t *testing.T) {
	const badSASS = `.section .text.host_read_kernel
.text.host_read_kernel:
/*0000*/ LDG.E.CONSTANT.F32 R4, [R2.64] ;
/*0010*/ LDG.E.128.CONSTANT R8, [R6.64] ;
/*0020*/ LDG.E.F32 R12, [R10.64] ;
/*0030*/ LDC R14, c[0x0][0x160] ;
/*0040*/ EXIT ;
`
	d, err := ParseString(badSASS)
	if err != nil {
		t.Fatal(err)
	}
	rep := AuditNonCoherentHostLoad(d.Functions[0])
	if rep.Pass || len(rep.Findings) != 2 {
		t.Fatalf("got pass=%v findings=%d, want fail with 2 findings", rep.Pass, len(rep.Findings))
	}
	got0 := rep.Findings[0].String()
	if !strings.HasPrefix(got0, "host_read_kernel:0x0000: noncoherent-host-load: ") || strings.Contains(got0, "\n") {
		t.Fatalf("unexpected diagnostic format: %q", got0)
	}
	got1 := rep.Findings[1].String()
	if !strings.HasPrefix(got1, "host_read_kernel:0x0010: noncoherent-host-load: ") {
		t.Fatalf("unexpected diagnostic format: %q", got1)
	}

	const cleanSASS = `.section .text.coherent_kernel
.text.coherent_kernel:
/*0000*/ LDG.E.SYS R4, [R2.64] ;
/*0010*/ LDG.E.128 R8, [R6.64] ;
/*0020*/ EXIT ;
`
	dc, err := ParseString(cleanSASS)
	if err != nil {
		t.Fatal(err)
	}
	crep := AuditNonCoherentHostLoad(dc.Functions[0])
	if !crep.Pass || len(crep.Findings) != 0 {
		t.Fatalf("clean kernel failed: %+v", crep.Findings)
	}
	if !AuditNonCoherentHostLoad(nil).Pass {
		t.Fatal("nil function should pass")
	}
}

func TestAuditUnusedCTAIDDim(t *testing.T) {
	const kernel1D = `.section .text.linear_kernel
.text.linear_kernel:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ EXIT ;
`
	d, err := ParseString(kernel1D)
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Functions[0]

	if rep := AuditUnusedCTAIDDim(fn, [3]uint32{64, 1, 1}); !rep.Pass {
		t.Fatalf("1D grid unexpectedly failed: %+v", rep.Findings)
	}
	repY := AuditUnusedCTAIDDim(fn, [3]uint32{64, 4, 1})
	if repY.Pass || len(repY.Findings) != 1 || repY.Findings[0].Dim != "Y" {
		t.Fatalf("2D grid without SR_CTAID.Y: got %+v, want 1 Y finding", repY)
	}
	if !strings.HasPrefix(repY.Findings[0].String(), "linear_kernel:0x0: unused-ctaid-y: ") {
		t.Fatalf("unexpected diagnostic format: %q", repY.Findings[0].String())
	}

	repYZ := AuditUnusedCTAIDDim(fn, [3]uint32{8, 2, 3})
	if repYZ.Pass || len(repYZ.Findings) != 2 {
		t.Fatalf("3D grid without SR_CTAID.Y/Z: got %+v, want 2 findings", repYZ)
	}

	const kernel2D = `.section .text.tile_2d
.text.tile_2d:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ S2R R3, SR_CTAID.Y ;
/*0020*/ EXIT ;
`
	d2, err := ParseString(kernel2D)
	if err != nil {
		t.Fatal(err)
	}
	if rep := AuditUnusedCTAIDDim(d2.Functions[0], [3]uint32{64, 4, 1}); !rep.Pass {
		t.Fatalf("2D kernel with SR_CTAID.Y failed: %+v", rep.Findings)
	}
	if !AuditUnusedCTAIDDim(nil, [3]uint32{1, 4, 1}).Pass {
		t.Fatal("nil function should pass")
	}
}
