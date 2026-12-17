package sass_test

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestDefsUsesWaitOpcodes checks DefsUses on lines of real listings for
// the opcodes the wait classifier most often met outside the covered
// subset. Each line is from the Llama-3.2-1B serving capture (sm_121), a
// witness in testdata/liverange or testdata/waits; the definitions and
// uses are those nvdisasm's wide life ranges mark on it.
func TestDefsUsesWaitOpcodes(t *testing.T) {
	tests := []struct {
		pred, opcode, operands string
		defs, uses             string
	}{
		// The carry-out of LEA is a definition, and the carry-in of the
		// .X forms, after the shift, is a use.
		{"", "LEA", "R14, P0, R12, UR10, 0x2", "P0 R14", "R12 UR10"},
		{"", "LEA.HI.X", "R15, R12, UR11, R13, 0x2, P0", "R15", "P0 R12 R13 UR11"},
		{"", "LEA.HI.X.SX32", "R11, R12, R21, 0x1, P0", "R11", "P0 R12 R21"},
		{"", "LEA.HI", "R11, R0, R0, RZ, 0x1", "R11", "R0"},
		{"", "LEA", "R2, R13, UR6, 0x10", "R2", "R13 UR6"},
		{"", "LEA", "R0, R4, -R4, 0x3", "R0", "R4"},
		{"", "ULEA", "UR14, UP0, UR4, UR12, 0x2", "UP0 UR14", "UR12 UR4"},
		{"", "ULEA", "URZ, UP0, UR8, UR20, 0x2", "UP0", "UR20 UR8"},
		{"", "ULEA.HI.X", "UR15, UR4, UR13, UR15, 0x2, UP0", "UR15", "UP0 UR13 UR15 UR4"},
		// FSETP writes its first two operands; a negated predicate and
		// an absolute value are still uses.
		{"", "FSETP.GEU.AND", "P0, PT, R0, -126, PT", "P0", "R0"},
		{"", "FSETP.EQ.OR", "P0, PT, R2, RZ, !P0", "P0", "P0 R2"},
		{"", "FSETP.NEU.FTZ.AND", "P2, PT, |R0|.reuse, +INF , PT", "P2", "R0"},
		{"@P0", "FSETP.GT.AND", "P1, PT, R2, RZ, PT", "P1", "P0 R2"},
		{"", "FSEL", "R5, R5, |R0|, !P0", "R5", "P0 R0 R5"},
		{"", "FSEL", "R11, R14, R11, P0", "R11", "P0 R11 R14"},
		{"", "FMNMX", "R0, R0, UR6, !PT", "R0", "R0 UR6"},
		{"", "FMNMX.NAN", "R18, R25, R18, !PT", "R18", "R18 R25"},
		// MUFU.RCP64H reads the high word of a double: one register.
		{"", "MUFU.EX2", "R4, R0", "R4", "R0"},
		{"", "MUFU.RSQ", "R0, -QNAN ", "R0", ""},
		{"", "MUFU.RCP", "R5, UR8", "R5", "UR8"},
		{"", "MUFU.RCP64H", "R13, R9", "R13", "R9"},
		{"", "FCHK", "P0, R0, R15", "P0", "R0 R15"},
		{"", "FCHK", "P0, RZ, R3", "P0", "R3"},
		{"", "HADD2.F32", "R0, -RZ, R0.H0_H0", "R0", "R0"},
		{"", "HADD2", "R12, R12.H0_H0, R12.H1_H1", "R12", "R12"},
		{"", "HADD2.SAT", "R12, R12, R5", "R12", "R12 R5"},
		{"", "VIMNMX.S32", "R0, R0, UR6, PT", "R0", "R0 UR6"},
		{"", "VIMNMX.U32", "R12, R5, R12, PT", "R12", "R12 R5"},
		{"", "UVIMNMX.S32", "UR7, UR10, UR6, UPT", "UR7", "UR10 UR6"},
		// The 64-bit IMNMX names pairs and leads with two predicate
		// destinations, PT in every listing seen.
		{"", "IMNMX.S64", "PT, PT, R2, R6, R2, PT, !PT", "R2 R3", "R2 R3 R6 R7"},
		{"", "IMNMX.U64", "PT, PT, R12, R6, UR14, !PT, !PT", "R12 R13", "R6 R7 UR14 UR15"},
		// USHF.L.U64.HI shifts a 64-bit value but writes and reads 32-bit
		// halves.
		{"", "USHF.L.U64.HI", "UR12, UR4, UR6, URZ", "UR12", "UR4 UR6"},
		{"", "USHF.R.S32.HI", "UR4, URZ, 0x1, UR4", "UR4", "UR4"},
		{"@!P0", "R2UR", "UR21, R4", "UR21", "P0 R4"},
		{"", "WARPSYNC.ALL", "", "", ""},
		{"@P0", "BREAK.RELIABLE", "B1", "", "P0"},
		{"@P0", "BREAK.RELIABLE", "P1, B1", "", "P0 P1"},
		// A 64-bit ISETP compares register pairs.
		{"", "ISETP.GE.S64.AND", "P0, PT, R6, UR10, PT", "P0", "R6 R7 UR10 UR11"},
		{"", "ISETP.GE.U64.AND", "P2, PT, R20, R2, PT", "P2", "R2 R20 R21 R3"},
		// F2I to a 64-bit integer writes a pair from one register, as
		// in testdata/liverange/f2i64.cu; to a 32-bit one it writes one.
		{"", "F2I.U64.TRUNC", "R8, R8", "R8 R9", "R8"},
		{"", "F2I.S64.TRUNC", "R10, R12", "R10 R11", "R12"},
		{"@P0", "F2I.U64.TRUNC", "R26, R8", "R26 R27", "P0 R8"},
		{"", "F2I.U32.TRUNC.NTZ", "R4, R13", "R4", "R13"},
		{"", "F2I.NTZ", "R26, R19", "R26", "R19"},
		// Classify takes an opcode in either case, and so must the
		// widths.
		{"", "f2i.u64.trunc", "R8, R8", "R8 R9", "R8"},
		{"", "i2f.u64", "R4, R6", "R4", "R6 R7"},
		// The 64-bit division subroutines and mulhi_probe of
		// testdata/liverange/defsuses.cu.
		// A predicate just after the destination of IADD or IMAD is a
		// carry-out, and IMAD.HI.U32 adds a pair to the product, with a
		// carry-out or without: mulhi_probe loads c into R7 and zeroes R6.
		{"", "IADD", "R17, P3, R21, R18", "P3 R17", "R18 R21"},
		{"", "IADD.X", "R13, R18, R13, P1", "R13", "P1 R13 R18"},
		{"", "IMAD.WIDE.U32", "R22, P1, R18, R21, R22", "P1 R22 R23", "R18 R21 R22 R23"},
		{"", "IMAD.HI.U32", "R21, P3, R15, R18, R20", "P3 R21", "R15 R18 R20 R21"},
		{"", "IMAD.HI.U32", "R11, R3, R4, R6", "R11", "R3 R4 R6 R7"},
		{"", "SEL.64", "R14, R14, -0x1, P1", "R14 R15", "P1 R14 R15"},
		{"", "USEL", "UR4, UR4, UR8, !UP0", "UR4", "UP0 UR4 UR8"},
		{"", "USEL.64", "UR4, UR4, UR12, !UP0", "UR4 UR5", "UP0 UR12 UR13 UR4 UR5"},
		// RET returns to the address in a register pair.
		{"", "RET.REL.NODEC", "R14 `(div64_probe)", "", "R14 R15"},
		// sm_121a matrix fragments, packed half multiply and uniform conversion.
		{"", "IMMA.16816.S8.S8", "R40, R40.ROW, R92.COL, RZ", "R40 R41 R42 R43", "R40 R41 R92"},
		{"", "IMMA.16832.S8.S8", "R56, R76.ROW, R56.COL, RZ", "R56 R57 R58 R59", "R56 R57 R76 R77 R78 R79"},
		{"", "imma.16832.s8.s8", "R20, R12.ROW, R16.COL, R24", "R20 R21 R22 R23", "R12 R13 R14 R15 R16 R17 R24 R25 R26 R27"},
		{"", "HMUL2", "R46, R46, R71", "R46", "R46 R71"},
		{"", "UI2FP.F32.U32", "UR4, UR10", "UR4", "UR10"},
		{"", "P2R", "R16, PR, RZ, 0x40", "R16", "P6"},
		{"@!P3", "P2R", "R8, PR, RZ, 0x5", "R8", "P0 P2 P3"},
	}
	for _, tt := range tests {
		t.Run(strings.TrimSpace(tt.pred+" "+tt.opcode+" "+tt.operands), func(t *testing.T) {
			defs, uses, ok := sass.DefsUses(sass.Instruction{Predicate: tt.pred, Opcode: tt.opcode, Operands: tt.operands})
			if !ok {
				t.Fatalf("%s unclassified", tt.opcode)
			}
			if got := regSet(defs); got != tt.defs {
				t.Errorf("defs = %q, want %q", got, tt.defs)
			}
			if got := regSet(uses); got != tt.uses {
				t.Errorf("uses = %q, want %q", got, tt.uses)
			}
		})
	}
}

func TestP2RRefusesUnknownMask(t *testing.T) {
	for _, args := range []string{"R0, PR, RZ", "R0, PR, RZ, R7", "R0, PR, RZ, 0x80", "R0, PR, R2, 0x1", "R0, UPR, RZ, 1"} {
		if _, _, ok := sass.DefsUses(sass.Instruction{Opcode: "P2R", Operands: args}); ok {
			t.Errorf("classified P2R %s", args)
		}
	}
}

// TestClassifyRefusesUnseenModifiers checks that an opcode covered only
// with listed modifiers is refused with any other, forms no witness holds.
func TestClassifyRefusesUnseenModifiers(t *testing.T) {
	for _, op := range []string{"IMMA.1688.S8.S8", "IMMA.16816.S8.U8", "IMMA.16832.S8.S8.SATFINITE", "HMUL2.FTZ", "UI2FP.F32.U64", "UI2FP", "P2R.B1",
		"WARPSYNC.EXCLUSIVE", "USHF.R.S64", "HADD2.BF16_V2", "MUFU.EX2.F16", "IMNMX.S32", "FSEL.FTZ", "R2UR.64", "F2I.F64.TRUNC", "F2I.U64.F64.TRUNC", "F2I.S64.F64.TRUNC",
		// F2I to a 64-bit integer is covered as F2I.U64.TRUNC and
		// F2I.S64.TRUNC alone. nvdisasm prints the next five for the
		// other roundings; no build recorded here holds the rest.
		"F2I.U64", "F2I.S64", "F2I.U64.FLOOR", "F2I.S64.FLOOR", "F2I.U64.CEIL",
		"F2I.FTZ.U64.TRUNC", "F2I.FTZ.S64.TRUNC", "F2I.U64.NTZ", "F2I.U64.TRUNC.NTZ", "F2I.S64.TRUNC.NTZ",
		"F2I.U64.S64.TRUNC", "F2I.S64.S64", "F2I.U32.U64.TRUNC", "F2I.U64.U32.TRUNC", "F2I.U64.U64.TRUNC",
		"F2I.U64.TRUNC.TRUNC", "F2I.TRUNC.U64", "F2I.U64.TRUNC.FLOOR",
	} {
		if _, ok := sass.Classify(op); ok {
			t.Errorf("Classify(%q) = true, want false", op)
		}
	}
	for _, op := range []string{"WARPSYNC.ALL", "WARPSYNC.COLLECTIVE", "LEA.HI.X.SX32", "FSETP.GTU.FTZ.AND", "MUFU.RSQ64H", "BREAK.RELIABLE", "BREAK"} {
		if _, ok := sass.Classify(op); !ok {
			t.Errorf("Classify(%q) = false, want true", op)
		}
	}
}

// regSet returns the sorted, distinct register names of rs, joined by
// spaces.
func regSet(rs []sass.Register) string {
	var s []string
	for _, r := range rs {
		s = append(s, r.String())
	}
	slices.Sort(s)
	return strings.Join(slices.Compact(s), " ")
}

// TestCollectiveRegionEndsBlocks checks that WARPSYNC.COLLECTIVE and
// ENDCOLLECTIVE, which open and close the region a divergent vote runs in,
// each end a basic block in convert.cu's listings, so that no reordering
// moves an instruction into or out of the region.
func TestCollectiveRegionEndsBlocks(t *testing.T) {
	seen := map[string]int{}
	for _, path := range []string{"testdata/liverange/convert.sm_90.wide.sass", "testdata/liverange/convert.sm_121a.wide.sass"} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		d, err := sass.ParseString(string(data))
		if err != nil {
			t.Fatal(err)
		}
		for _, fn := range d.Functions {
			for _, b := range sass.BasicBlocks(fn) {
				for n, inst := range b.Instructions {
					op := inst.Opcode
					if op != "WARPSYNC.COLLECTIVE" && op != "ENDCOLLECTIVE" {
						continue
					}
					seen[op]++
					if n != len(b.Instructions)-1 {
						t.Errorf("%s %s %#x %s: instruction %d of a %d-instruction block, want the last", path, fn.Name, inst.Address, op, n, len(b.Instructions))
					}
				}
			}
		}
	}
	for _, op := range []string{"WARPSYNC.COLLECTIVE", "ENDCOLLECTIVE"} {
		if seen[op] == 0 {
			t.Errorf("no listing holds %s", op)
		}
	}
}
