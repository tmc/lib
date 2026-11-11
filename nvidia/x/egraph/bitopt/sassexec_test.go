package bitopt

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// The want values in these tables are worked by hand from the PTX ISA
// definitions of prmt.b32, shf and lop3.b32, not computed by this package.

func TestExecSASSInstructions(t *testing.T) {
	tests := []struct {
		name string
		body string
		in   []uint32
		want uint32
	}{
		{"shf.l lo", "SHF.L.U32 R8, R6, 0x4, R7", []uint32{0x12345678, 0x9abcdef0}, 0x23456780},
		{"shf.l hi", "SHF.L.U32.HI R8, R6, 0x4, R7", []uint32{0x12345678, 0x9abcdef0}, 0xabcdef01},
		{"shf.l rotate", "SHF.L.U32.HI R8, R6, 0xa, R6", []uint32{0x80000001, 0}, 0x00000600},
		{"shf.r hi", "SHF.R.U32.HI R8, RZ, 0x8, R6", []uint32{0x12345678, 0}, 0x00123456},
		{"shf.r lo", "SHF.R.U32 R8, R6, 0x8, R7", []uint32{0x12345678, 0x9abcdef0}, 0xf0123456},
		{"lop3 and", "LOP3.LUT R8, R6, 0xff00ff, RZ, 0xc0, !PT", []uint32{0x12345678, 0}, 0x00340078},
		{"lop3 or", "LOP3.LUT R8, R6, R7, RZ, 0xfc, !PT", []uint32{0x12340000, 0x00005678}, 0x12345678},
		{"lop3 xor", "LOP3.LUT R8, R6, R7, RZ, 0x3c, !PT", []uint32{0xffff0000, 0x0ff00ff0}, 0xf00f0ff0},
		{"iadd3", "IADD3 R8, R6, 0x7700, RZ", []uint32{0x100, 0}, 0x7800},
		{"prmt", "PRMT R8, R6, 0xb3a2, R7", []uint32{0x8070ff01, 0}, 0xff800070},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			listing := rawListing(tt.body, "R8")
			got, err := execSASS(listing, tt.in, 1)
			if err != nil {
				t.Fatalf("execSASS: %v\n%s", err, listing)
			}
			if got[0] != tt.want {
				t.Errorf("%s on %#08x = %#08x, want %#08x", tt.body, tt.in, got[0], tt.want)
			}
		})
	}
}

// rawListing returns a listing in the form FormatSASSListing writes, with
// body, a raw instruction, after the loads of R6 and R7 and a store of out.
func rawListing(body, out string) string {
	listing, err := FormatSASSListing("f", [2]string{}, []string{"R6", "R7"}, nil, []string{out})
	if err != nil {
		panic(err)
	}
	lines := strings.Split(listing, "\n")
	for i, l := range lines {
		if strings.Contains(l, "STG.E") {
			lines = slices.Insert(lines, i, strings.Replace(l, strings.TrimSpace(l[strings.Index(l, "*/")+2:]), body+" ;", 1))
			break
		}
	}
	pc := 0
	for i, l := range lines {
		if j := strings.Index(l, "/*"); j >= 0 && strings.HasPrefix(l[j+6:], "*/") {
			lines[i] = fmt.Sprintf("%s/*%04x*/%s", l[:j], pc, l[j+8:])
			pc += 0x10
		}
	}
	return strings.Join(lines, "\n")
}

func TestExecSASSRejects(t *testing.T) {
	for _, body := range []string{
		"SHF.L.W.U32.HI R8, R6, 0x4, R7", // a form the executor does not implement
		"LOP3.LUT R8, R6, R7, RZ, 0xfc, P0",
		"IADD3 R8, R9, 0x1, RZ", // R9 is never written
		"IADD3 RZ, R6, 0x1, RZ",
	} {
		_, err := execSASS(rawListing(body, "R6"), []uint32{1, 2}, 1)
		if err == nil || !strings.Contains(err.Error(), body) {
			t.Errorf("execSASS(%q) = %v, want an error naming the instruction", body, err)
		}
	}
}

// TestLoweringRuns runs the SASS each program lowers to and compares its
// stores with the program's outputs. The NVFP4 presets use funnel shifts,
// which a lowering that drops .HI computes as plain left shifts.
func TestLoweringRuns(t *testing.T) {
	p1, p2 := NVFP4Program1Word(), NVFP4Program2Word()
	sign := Program{
		Problem: Spec{Words: 2, Outputs: []uint32{0xffffffff}},
		Moves:   []Move{{Op: Perm, A: 0, B: 1, Sel: 0xb3a2}},
		Parts:   [][]Part{{{Move: 0, Mask: 0xffffffff}}},
	}
	funnel := Program{
		Problem: Spec{Words: 2, Outputs: []uint32{0xffffffff}},
		Moves:   []Move{{Op: Funnel, A: 0, B: 1, N: 7}},
		Parts:   [][]Part{{{Move: 0, Mask: 0xffffffff}}},
	}
	for name, p := range map[string]*Program{"nvfp4-1word": &p1, "nvfp4-2word": &p2, "prmt-sign": &sign, "funnel": &funnel} {
		t.Run(name, func(t *testing.T) {
			if err := checkLowering(p); err != nil {
				t.Error(err)
			}
		})
	}
}

// TestVerifySASSEquivRunsLowering checks that VerifySASSEquiv fails when a
// and b share a lowering defect that the symbolic comparison cannot see.
func TestVerifySASSEquivRunsLowering(t *testing.T) {
	p := NVFP4Program1Word()
	if err := VerifySASSEquiv(&p, &p, E2M1ToBF16Spec(1)); err != nil {
		t.Fatalf("VerifySASSEquiv(p, p): %v", err)
	}
	listing, err := p.SASS([2]string{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	broken := strings.Replace(listing, "SHF.L.U32.HI", "SHF.L.U32", 1)
	if broken == listing {
		t.Fatal("NVFP4Program1Word lowers to no SHF.L.U32.HI")
	}
	res, err := CompareSASS(listing, broken)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("symbolic comparison of the listing with its .HI dropped: %v", res.Verdict)
	q := []uint32{0x70000000} // the rotation moves bits 28-30 to 6-8, inside the mask
	got, err := execSASS(broken, q, len(p.Parts))
	if err != nil {
		t.Fatal(err)
	}
	if want := p.Eval(q); got[2] == want[2] {
		t.Errorf("listing with .HI dropped stores %#08x, the same as the program; the executor cannot tell SHF.L from SHF.L.HI", got)
	}
}
